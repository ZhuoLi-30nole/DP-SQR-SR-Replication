"""Source revisions that can share checkpoints under the same protocol."""

ORIGINAL_SOURCE_SHA256 = "895958e35f7b27ee03f302a6e4eb73205d760ca071e1a5048f8deb1ff4101410"
REFLECTION_SOURCE_SHA256 = "131df0f7315e6500aa51c323ae0a6cca4a98ac8ac8273d3fc0caa56a2091c01e"


def compatible_source(first, second):
    """The reflected proposal preserves the original conditional sampling law."""
    return first == second or {first, second} == {ORIGINAL_SOURCE_SHA256, REFLECTION_SOURCE_SHA256}
