# 集中页 slab、地址表、图缓冲、Host staging 与元数据预算的默认字节数。

"""Named allocation defaults with environment overrides.

Each helper returns the value these call sites previously hard-coded unless its
MEMT_* variable is set. They are functions rather than import-time constants so
an override installed after import still applies (tests, launchers, workers).
"""

import os

DEFAULT_PAGE_SLAB_BYTES = 2 << 20
DEFAULT_PAGE_ADDRESS_ENTRY_BYTES = 8
DEFAULT_GRAPH_BUFFER_GRANULARITY_BYTES = 2 << 20
DEFAULT_HOST_STAGING_MAX_BYTES = 64 << 20
DEFAULT_METADATA_BASE_BYTES = 16 << 20
DEFAULT_METADATA_PAGE_BYTES = 128 << 10
DEFAULT_PREFILL_ALIGNMENT = 4096


def _integer(name, default, *, minimum):
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer >= {minimum}") from error
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def page_slab_bytes():
    return _integer(
        "MEMT_PAGE_SLAB_BYTES", DEFAULT_PAGE_SLAB_BYTES, minimum=1
    )


def page_address_entry_bytes():
    """Address-table entry: one int64 page pointer."""
    return _integer(
        "MEMT_PAGE_ADDRESS_ENTRY_BYTES",
        DEFAULT_PAGE_ADDRESS_ENTRY_BYTES,
        minimum=1,
    )


def graph_buffer_granularity_bytes():
    return _integer(
        "MEMT_GRAPH_BUFFER_GRANULARITY_BYTES",
        DEFAULT_GRAPH_BUFFER_GRANULARITY_BYTES,
        minimum=1,
    )


def host_staging_max_bytes():
    return _integer(
        "MEMT_HOST_STAGING_MAX_BYTES", DEFAULT_HOST_STAGING_MAX_BYTES, minimum=1
    )


def metadata_base_bytes():
    return _integer(
        "MEMT_METADATA_BASE_BYTES", DEFAULT_METADATA_BASE_BYTES, minimum=0
    )


def metadata_page_bytes():
    return _integer(
        "MEMT_METADATA_PAGE_BYTES", DEFAULT_METADATA_PAGE_BYTES, minimum=0
    )
