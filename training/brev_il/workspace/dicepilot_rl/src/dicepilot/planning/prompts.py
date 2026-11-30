"""Prompts of the decomposition study, version 2 (after the 9-question smoke test on 2026-11-15):
  - goals / image: "Do not work out flips or rotations" (the smoke answers spent their whole budget on movements);
  - dsl: the sum goal says which die moves (the smoke answers put the moving die in the wrong place);
  - token budget 4096 for steps / goals / image (1024 truncated 9 of 27 smoke answers), run with vLLM.
The smoke-test version is kept in scripts/validation/plan_decompose_vlm.py.
Version 3 (2026-11-20): the numbering sentences follow the dice in the question (each die's "numbering", "ccw" when
missing): all "ccw" gives exactly the version 2 text; all "cw" (wooden numeral dice) says clockwise; a mix of the two
says which kind of die goes which way (printed numbers clockwise, pips counter-clockwise).

  prompt(variant, question) -> text;  variants: steps, goals, dsl, image
"""
from __future__ import annotations

VERSION = 3
INTRO = ("A robot arm works on a table with five dice. Directions are from the robot's point of view: front = towards "
         "the robot, back = away from it, left and right as the robot sees them. Every die has the numbers 1-6 on its "
         "faces, opposite faces add up to 7, and all dice are numbered alike. \"Top\" is the face pointing up, "
         "\"front\" the side face pointing towards the robot.\n")
TABLE_NOTE = "Dice (x = distance away from the robot, y grows to the robot's left):\n"
SKILLS = ("The robot has two skills, each acting on one die:\n"
          "- flip(die, face): brings a side face (front, back, left or right) to the top. How the faces move:\n"
          "    flipping the back face:  top=old back,  front=old top, back=old bottom, bottom=old front, left=old left,  right=old right\n"
          "    flipping the front face: top=old front, front=old top, back=old bottom, bottom=old back,  left=old right, right=old left\n"
          "    flipping the left face:  top=old left,  front=old top, back=old bottom, bottom=old right, left=old front, right=old back\n"
          "    flipping the right face: top=old right, front=old top, back=old bottom, bottom=old left,  left=old back,  right=old front\n"
          "  The bottom face cannot be flipped up directly: flip a side face first; the old bottom is then at the back.\n"
          "- rotate(die, direction): a quarter turn seen from above; top and bottom stay.\n"
          "    counterclockwise: front=old left, right=old front, back=old right, left=old back\n"
          "    clockwise:        front=old right, left=old front, back=old left, right=old back\n"
          "Only act on the dice the instruction asks for; do not change the others.\n")
ANS_STEPS = ("Think step by step, keeping track of every face after each skill, then give the answer as JSON on the "
             "last line: {\"steps\": [{\"skill\": \"flip\", \"die\": 3, \"face\": 6}, {\"skill\": \"rotate\", \"die\": 3, "
             "\"direction\": \"clockwise\"}]}. \"face\" is the number to bring to the top.")
ANS_GOALS = ("Decide which dice have to change and what each one must end up as. Do not work out flips or rotations; "
             "the robot does that. Think briefly, then give the answer as JSON on the last line: {\"goals\": "
             "[{\"die\": 3, \"top\": 6, \"front\": null}]}. \"front\" is the number that must face the robot, or null "
             "when the instruction does not fix it. List only the dice that have to end in a particular state.")
DSL = ("Translate the instruction into JSON for a planner. Do not solve the task.\n"
       "{\"dice\": SELECT, \"goal\": GOAL}\n"
       "SELECT is one of:\n"
       "  {\"all\": true}                  every die\n"
       "  {\"colour\": \"blue\"}             every die of that colour\n"
       "  {\"except_colour\": \"red\"}       every die except the one(s) of that colour\n"
       "  {\"top_parity\": \"odd\"}          every die whose top number is now odd (or \"even\")\n"
       "  {\"die\": DIE}                   one die\n"
       "  {\"others\": true}               every die except the reference die of a match goal\n"
       "GOAL is one of:\n"
       "  {\"top\": 6}                     the selected dice end with this number on top\n"
       "  {\"match\": DIE}                 the selected dice end with the same top and front faces as DIE\n"
       "  {\"sum_with\": DIE, \"total\": 8}  the selected die (SELECT = {\"die\": ...}, the one that moves) ends so that its "
       "top plus DIE's top equals total; DIE is the other die and does not move\n"
       "DIE = {\"colour\": \"red|yellow|green|blue\", \"position\": \"left|right|front|back\" or null}; position only when the "
       "instruction uses it to tell two dice of the same colour apart. Colours in English.\n"
       "Instruction: \"{s}\"\nOutput only the JSON.")
IMAGE_NOTE = ("The photo shows the dice (red, yellow, green or blue, about 3 cm, white numbers, the 6 underlined) on a "
              "black mat next to the robot arm. In this image 'left' (robot's view) is towards the {L}, 'right' towards "
              "the {R}, 'front' (nearer the robot) towards the {F}, 'back' towards the {B}. Each die is outlined and "
              "labelled with a white number in a black box next to it (the label is not a number on the die). Faces "
              "you cannot see follow from the numbering: opposite faces add up to 7, and looking at the corner where "
              "1, 2 and 3 meet, they go 1 -> 2 -> 3 {turn}.\n")
ANS_IMAGE = ("Decide which dice have to change and what each one must end up as. Do not work out flips or rotations; "
             "the robot does that. Think briefly, then give the answer as JSON on the last line: {\"goals\": "
             "[{\"label\": 2, \"top\": 6, \"front\": null}]}, with the label of each die. \"front\" is the number that "
             "must face the robot, or null when the instruction does not fix it. List only the dice that have to end in "
             "a particular state.")
MAX_TOKENS = {"steps": 4096, "goals": 4096, "image": 4096, "dsl": 200}


INTRO_MIXED = INTRO.replace("and all dice are numbered alike",
                            "and the dice with printed numbers are numbered as the mirror image of the dice with pips")
TURN = {"ccw": "counter-clockwise", "cw": "clockwise"}
TURN_MIXED = "clockwise on the dice with printed numbers and counter-clockwise on the dice with pips"


def numberings(q):
    return {d.get("numbering", "ccw") for d in q.get("dice", [])} or {"ccw"}


def intro(q):
    return INTRO if len(numberings(q)) == 1 else INTRO_MIXED


def turn(q):
    nb = numberings(q)
    return TURN[next(iter(nb))] if len(nb) == 1 else TURN_MIXED


def table(dice):
    rows = []
    for d in dice:
        f = d["faces"]
        rows.append(f"die {d['id']}: {d['colour']}, x={d['x_mm']:.0f} mm, y={d['y_mm']:.0f} mm; top {f['top']}, bottom "
                    f"{f['bottom']}, front {f['front']}, back {f['back']}, left {f['left']}, right {f['right']}")
    return TABLE_NOTE + "\n".join(rows) + "\n"


def prompt(v, q):
    ins = f"Instruction: \"{q['instruction']}\"\n"
    if v == "steps":
        return intro(q) + table(q["dice"]) + SKILLS + ins + ANS_STEPS
    if v == "goals":
        return intro(q) + table(q["dice"]) + ins + ANS_GOALS
    if v == "dsl":
        return DSL.replace("{s}", q["instruction"])
    if v == "image":
        return intro(q) + IMAGE_NOTE.format(turn=turn(q), **q["dirs"]) + ins + ANS_IMAGE
    raise ValueError(v)
