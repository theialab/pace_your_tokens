"""Map the detector's ScanNet-200 classes to the live map's stable functional colours.

The category shown to a player remains the detector's raw label. This mapping fixes the class
index stored in episode semantic cells and drawn on top-down map cells, so
``OBJECT_CATEGORIES`` keeps its stored order.
"""

from __future__ import annotations

from typing import Tuple


OTHER_OBJECT = "other_object"
#: The class of an object the detector named by a word the playing model named with
#: `detect` (`LiveState.detected`), whatever that word is.
ADDED_WORD = "added_word"

#: Each ScanNet-200 class the detector searches for (MSGNav's ``scannet200_classes.txt``),
#: grouped by map class. A class not listed is an `OTHER_OBJECT`; ``ceiling`` drops.
SCANNET200_TO_CATEGORY = {
    # wall
    "shower wall": "wall", "wall": "wall",
    # floor
    "floor": "floor", "shower floor": "floor",
    # structural_fixture
    "bar": "structural_fixture", "blackboard": "structural_fixture", "board": "structural_fixture",
    "bulletin board": "structural_fixture", "closet rod": "structural_fixture",
    "column": "structural_fixture", "divider": "structural_fixture", "door": "structural_fixture",
    "fireplace": "structural_fixture", "handicap bar": "structural_fixture",
    "ledge": "structural_fixture", "pillar": "structural_fixture",
    "projector screen": "structural_fixture", "rail": "structural_fixture",
    "shower": "structural_fixture", "shower curtain rod": "structural_fixture",
    "shower door": "structural_fixture", "shower head": "structural_fixture",
    "stair rail": "structural_fixture", "stairs": "structural_fixture",
    "structure": "structural_fixture", "window": "structural_fixture",
    "windowsill": "structural_fixture",
    # plumbing_fixture
    "bathtub": "plumbing_fixture", "paper towel dispenser": "plumbing_fixture",
    "plunger": "plumbing_fixture", "shower curtain": "plumbing_fixture", "sink": "plumbing_fixture",
    "soap dish": "plumbing_fixture", "soap dispenser": "plumbing_fixture",
    "toilet": "plumbing_fixture", "toilet paper dispenser": "plumbing_fixture",
    "toilet paper holder": "plumbing_fixture", "toilet seat cover dispenser": "plumbing_fixture",
    # lighting
    "ceiling light": "lighting", "lamp": "lighting", "light": "lighting",
    # appliance
    "clothes dryer": "appliance", "coffee kettle": "appliance", "coffee maker": "appliance",
    "dishwasher": "appliance", "fan": "appliance", "hair dryer": "appliance",
    "microwave": "appliance", "mini fridge": "appliance", "oven": "appliance",
    "radiator": "appliance", "range hood": "appliance", "refrigerator": "appliance",
    "stove": "appliance", "toaster": "appliance", "toaster oven": "appliance",
    "vacuum cleaner": "appliance", "washing machine": "appliance", "water cooler": "appliance",
    # electronics
    "computer tower": "electronics", "copier": "electronics", "headphones": "electronics",
    "keyboard": "electronics", "laptop": "electronics", "light switch": "electronics",
    "monitor": "electronics", "mouse": "electronics", "power outlet": "electronics",
    "power strip": "electronics", "printer": "electronics", "projector": "electronics",
    "speaker": "electronics", "telephone": "electronics", "tv": "electronics",
    # sleeping
    "bed": "sleeping", "mattress": "sleeping",
    # seating
    "armchair": "seating", "bench": "seating", "chair": "seating", "couch": "seating",
    "folded chair": "seating", "office chair": "seating", "ottoman": "seating", "seat": "seating",
    "sofa chair": "seating", "stool": "seating",
    # surface_table
    "bathroom counter": "surface_table", "coffee table": "surface_table",
    "counter": "surface_table", "desk": "surface_table", "dining table": "surface_table",
    "end table": "surface_table", "kitchen counter": "surface_table", "table": "surface_table",
    # storage
    "backpack": "storage", "bag": "storage", "basket": "storage", "bathroom cabinet": "storage",
    "bin": "storage", "bookshelf": "storage", "box": "storage", "cabinet": "storage",
    "case of water bottles": "storage", "closet": "storage", "coat rack": "storage",
    "container": "storage", "crate": "storage", "dish rack": "storage", "dresser": "storage",
    "file cabinet": "storage", "guitar case": "storage", "kitchen cabinet": "storage",
    "laundry basket": "storage", "laundry hamper": "storage", "luggage": "storage",
    "nightstand": "storage", "paper bag": "storage", "purse": "storage", "rack": "storage",
    "recycling bin": "storage", "shelf": "storage", "storage container": "storage",
    "storage organizer": "storage", "suitcase": "storage", "tool box": "storage",
    "trash bin": "storage", "trash can": "storage", "tv stand": "storage", "wardrobe": "storage",
    # soft_furnishing_decor
    "alarm clock": "soft_furnishing_decor", "blanket": "soft_furnishing_decor",
    "blinds": "soft_furnishing_decor", "calendar": "soft_furnishing_decor",
    "candle": "soft_furnishing_decor", "clock": "soft_furnishing_decor",
    "clothes": "soft_furnishing_decor", "curtain": "soft_furnishing_decor",
    "cushion": "soft_furnishing_decor", "decoration": "soft_furnishing_decor",
    "mat": "soft_furnishing_decor", "mirror": "soft_furnishing_decor",
    "picture": "soft_furnishing_decor", "pillow": "soft_furnishing_decor",
    "plant": "soft_furnishing_decor", "poster": "soft_furnishing_decor",
    "potted plant": "soft_furnishing_decor", "sign": "soft_furnishing_decor",
    "stuffed animal": "soft_furnishing_decor", "towel": "soft_furnishing_decor",
    "whiteboard": "soft_furnishing_decor",
}

#: Fixed order of the object classes stored in episode semantic cells.
OBJECT_CATEGORIES: Tuple[str, ...] = (
    "structural_fixture", "plumbing_fixture", "lighting", "appliance",
    "electronics", "sleeping", "seating", "surface_table", "storage",
    "soft_furnishing_decor", OTHER_OBJECT, ADDED_WORD,
)


# ── The palette ─────────────────────────────────────────────────────────────
# One source of truth for the colours a live map paints with. `get_live_map` reports the names
# and the hex strings together, so the browser indexes the order the server classified with.

def _rgb(value: str) -> Tuple[int, int, int]:
    """``"rrggbb"`` as an RGB triple."""
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


#: Structural fills. Semantic objects retain their functional colours; measured floor and
#: obstacle geometry determine navigation independently.
WALL_RGB = _rgb("dbe4ec")
FLOOR_RGB = _rgb("3f4b5c")

#: One colour per functional bucket.
CATEGORY_RGB = {
    "structural_fixture": _rgb("6f9c3a"),
    "plumbing_fixture": _rgb("2b9fb0"),
    "lighting": _rgb("f2e14a"),
    "appliance": _rgb("b5502e"),
    "electronics": _rgb("6a5cc4"),
    "sleeping": _rgb("8f79db"),
    "seating": _rgb("d98e3f"),
    "surface_table": _rgb("4fa8d1"),
    "storage": _rgb("8a6a3a"),
    "soft_furnishing_decor": _rgb("c85a82"),
    OTHER_OBJECT: _rgb("8a94a3"),
    ADDED_WORD: _rgb("00e6ff"),
}


def class_rgb(name: str) -> Tuple[int, int, int]:
    """The colour for one semantic class name, structural names included."""
    if name == "wall":
        return WALL_RGB
    if name == "floor":
        return FLOOR_RGB
    return CATEGORY_RGB.get(name, CATEGORY_RGB[OTHER_OBJECT])


def hex_of(rgb: Tuple[int, int, int]) -> str:
    """``"#rrggbb"`` for one triple, as a browser stylesheet wants it."""
    return "#%02x%02x%02x" % rgb
