import re

RELATIONS = ["on top of", "beside", "in front of"]


def parse_instruction(instruction):
    text = (instruction or "").lower().strip().rstrip(".")
    if not text:
        raise ValueError("Empty instruction")
    relation = next((r for r in RELATIONS if r in text), None)
    if relation is None:
        raise ValueError("Unsupported spatial relation")
    m = re.search(r"pick up the (.+?) and place it", text)
    if not m:
        raise ValueError("Cannot identify target object")
    ref = re.search(re.escape(relation) + r" the (.+)$", text)
    if not ref:
        raise ValueError("Cannot identify reference object")
    return {"target": m.group(1).strip(), "reference": ref.group(1).strip(), "relation": relation}


def to_object_id(name):
    return name.strip().lower().replace(" ", "_")


if __name__ == "__main__":
    print(parse_instruction("Pick up the red mug and place it beside the blue box."))
