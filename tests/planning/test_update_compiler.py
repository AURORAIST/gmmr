import pytest

from gmmr.core.descriptor import LayoutDescriptor, MatrixDescriptor
from gmmr.core.region import Region
from gmmr.planning.update_compiler import UpdateSpec, compile_update


def descriptor(shape, page=(2, 2), epoch=0):
    return MatrixDescriptor("float32", shape, page, LayoutDescriptor("test", (0, 1), epoch))


def plan(base, target, writes=(), fill=False):
    return compile_update(UpdateSpec(target, writes, fill), base, base_manifest_id="m1")


def test_partial_and_full_pages():
    d = descriptor((4, 4))
    transitions = list(plan(d, d, (Region((0, 0), (2, 2)),
                                   Region((2, 2), (3, 3)))).transitions())
    assert [t.kind for t in transitions] == ["PRODUCE", "INHERIT", "INHERIT", "MERGE"]
    assert sum(r.size for r in transitions[-1].preserve) == 3


def test_append_boundary():
    old, new = descriptor((3, 2)), descriptor((5, 2))
    transitions = list(plan(old, new, (Region((3, 0), (5, 2)),)).transitions())
    assert [t.kind for t in transitions] == ["INHERIT", "MERGE", "PRODUCE"]
    assert transitions[1].preserve == (Region((2, 0), (3, 2)),)


def test_shrink():
    transitions = list(plan(descriptor((5, 2)), descriptor((3, 2))).transitions())
    assert [t.kind for t in transitions] == ["INHERIT", "MERGE", "DROP"]


def test_growth_requires_initialization():
    old, new = descriptor((2, 2)), descriptor((3, 3))
    with pytest.raises(ValueError, match="initialization"):
        plan(old, new)
    transitions = list(plan(old, new, fill=True).transitions())
    assert sum(r.size for t in transitions for r in t.initialize) == 5


def test_overlap_rejected():
    d = descriptor((4, 4))
    with pytest.raises(ValueError, match="overlapping"):
        plan(d, d, (Region((0, 0), (2, 2)), Region((1, 1), (3, 3))))


def test_relayout_requires_epoch():
    with pytest.raises(ValueError, match="relayout"):
        plan(descriptor((4, 4)), descriptor((4, 4), page=(4, 2)))


def test_relayout_source_fragments():
    old = descriptor((4, 4), page=(2, 4))
    new = descriptor((4, 4), page=(4, 2), epoch=1)
    transitions = list(plan(old, new).transitions())
    assert [t.kind for t in transitions] == ["MERGE", "MERGE", "DROP", "DROP"]
    for t in transitions[:2]:
        assert {q for q, _ in t.source_fragments} == {(0, 0), (1, 0)}
        assert sum(r.size for _, r in t.source_fragments) == 8


def test_sparse_groups_and_duplicates():
    d = descriptor((4, 4))
    p = compile_update(UpdateSpec(d, sparse=((0, 0), (1, 1), (3, 3))),
                       d, base_manifest_id="m1")
    ts = list(p.transitions())
    assert [t.kind for t in ts] == ["MERGE", "INHERIT", "INHERIT", "MERGE"]
    assert sum(r.size for t in ts for r in t.writes) == 3
    assert sum(r.size for r in ts[0].preserve) == 2
    with pytest.raises(ValueError, match="duplicate"):
        UpdateSpec(d, sparse=((0, 0), (0, 0)))
    with pytest.raises(ValueError, match="outside"):
        UpdateSpec(d, sparse=((4, 0),))
    with pytest.raises(ValueError, match="overlaps"):
        UpdateSpec(d, (Region((0, 0), (2, 2)),), sparse=((1, 1),))


def test_sparse_initializes_growth():
    old, new = descriptor((1, 2)), descriptor((2, 2))
    p = compile_update(UpdateSpec(new, sparse=((1, 0), (1, 1))),
                       old, base_manifest_id="m1")
    assert not list(p.transitions())[0].initialize



@pytest.mark.parametrize("old_shape,new_shape", [((0, 2), (3, 3)), ((3, 3), (0, 2)),
                                                   ((3, 5), (5, 3)), ((4, 4), (4, 4))])
def test_element_partition(old_shape, new_shape):
    from itertools import product

    def cells(region):
        return set(product(*(range(a, b) for a, b in zip(region.starts, region.stops))))

    old, new = descriptor(old_shape), descriptor(new_shape)
    seen = set()
    for t in plan(old, new, fill=True).transitions():
        if t.kind == "DROP":
            assert t.new_region is None
            continue
        pieces = [cells(r) for r in t.writes + t.preserve + t.initialize]
        union = set().union(*pieces)
        assert sum(map(len, pieces)) == len(union)
        assert union == cells(t.new_region)
        assert not seen & union
        seen |= union
    assert seen == cells(Region.full(new_shape))
