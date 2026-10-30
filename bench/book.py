"""A long novel for the test bench, written by this script so it's original and the same every time.

"The Saltmarsh Light" runs to 30 chapters (about 53,000 words, far more than a free brain is sent at once). Most of it
is ordinary scene-setting made from the templates below, with a set of planted facts placed in particular chapters.
The long-book tasks ask about those facts: some sit in one chapter, some need two distant chapters put together, and
some need the shape of the whole book (who appears where, how it ends, what contradicts what).
"""

import random

TITLE = "the-saltmarsh-light.txt"

PEOPLE = ["Elena", "Tomas", "Ida", "Dr Hollis", "Wren", "Marek", "Old Brannock", "Agnes"]
PLACES = ["the harbour wall", "the lighthouse steps", "the post office", "the chapel on the hill", "the ferry slipway",
          "the Gannet Inn", "the saltmarsh path", "the quarry road", "the lifeboat shed", "the fish market"]
WEATHER = ["The rain came in sideways off the estuary", "A thin fog sat on the water", "The wind dropped for an hour",
           "Hail rattled the slates", "The sky was the colour of pewter", "A low sun broke under the cloud",
           "The tide was a long way out", "Spray came over the wall in sheets", "The gulls had gone quiet",
           "It was the kind of cold that got into the bones of the houses"]
DOING = ["mended a net that didn't need mending", "counted the boats in the harbour", "carried a crate of bottles up the hill",
         "stood a while without speaking", "read the shipping forecast aloud", "swept the step for the third time",
         "wrote a list and then crossed most of it out", "watched the ferry turn at the mouth of the estuary",
         "brought in the washing before the rain", "sorted the post into piles by street", "lit the stove and waited for it to draw",
         "walked the length of the sea wall and back", "pulled weed from the mooring ropes", "talked about the price of diesel"]
SENSE = ["The air smelt of tar and wet stone.", "Somewhere a door banged in the wind.", "The bell buoy clanged out past the bar.",
         "Coal smoke hung low over the roofs.", "A radio played dance music in an upstairs room.", "The kettle ticked as it cooled.",
         "Water ran in the gutters, brown with sand.", "The streetlamps came on one at a time.", "A dog barked twice and stopped.",
         "Boots scraped on the cobbles outside."]
TALK = ["\"It'll blow itself out by morning,\" {a} said.", "\"You'll catch your death out here,\" {a} told {b}.",
        "\"Did you hear the forecast?\" {a} asked. {b} shook their head.", "\"Leave it,\" said {a}. \"It isn't ours to worry about.\"",
        "\"The ferry's late again,\" {a} said, to nobody in particular.", "{a} laughed at something {b} said, though it wasn't funny.",
        "\"Same as always,\" said {a}, when {b} asked how things were.", "\"There's soup if you want it,\" {a} said."]
THOUGHT = ["{a} thought about the winter the harbour froze.", "{a} wondered how long the village could go on like this.",
           "{a} remembered the summer fair, the bunting and the brass band.", "{a} had the feeling of being watched, and dismissed it.",
           "{a} decided to say nothing, for now.", "{a} meant to write to the council about the road again.",
           "{a} kept meaning to fix the gate.", "{a} could not remember when the light had last been painted."]

# Planted facts: chapter number -> sentences placed in the middle of that chapter.
FACTS = {
    2: ["Tomas kept the spare key to the lamp room in a tobacco tin behind the post office clock, where nobody would think to look."],
    3: ["On the ferry rail stood a man in a grey coat, who watched Elena all the way across and never once looked at the water."],
    4: ["\"That light hasn't failed once in forty years,\" Tomas said, and he said it as if he had been asked to."],
    5: ["The man in the grey coat signed the Gannet Inn's register in a careful slanting hand: S. Harrow, no address given.",
        "Agnes, who kept the inn, noticed he paid a week in advance in new notes."],
    6: ["Ida Marchetti had green eyes, sharp as sea glass, and she looked at Elena with them for a long time before she spoke."],
    8: ["Wren's dog was a wiry brown terrier called Biscuit, and it went everywhere she went, even into chapel."],
    9: ["In the library, among the old shipping papers, Elena found a photograph of the man in the grey coat. The caption named him: Silas Crane, salvage agent, of Hull."],
    11: ["Elena climbed the lighthouse steps and counted them as her father had taught her: one hundred and twelve."],
    12: ["A tall woman in an oilskin came off the evening ferry and introduced herself as Captain Okafor of the coastguard."],
    14: ["Dr Hollis admitted, at last, that he had signed the death certificate for Elena's father without ever seeing the body."],
    17: ["The brass key from the tobacco tin opened the chart room, and inside it the charts for the night of the wreck were missing."],
    18: ["The logbook entry was unmistakable: the light had failed at 02:40 on the night the Marigold went down on the Sker Bank."],
    21: ["Ida laid the inn register beside the logbook. The slanting hand that wrote S. Harrow was the same hand that wrote the 02:40 entry."],
    23: ["Old Brannock said the Marigold had been sold twice in a year, the second time to a company nobody in the village had heard of."],
    26: ["The insurance papers Okafor found showed what the Marigold had really been carrying: forty crates of quarry explosives, declared as farm machinery."],
    27: ["Ida turned her brown eyes on Crane and asked him, very quietly, how much the insurance had paid."],
    29: ["Silas Crane was taken off the island on the morning ferry, in handcuffs, with Captain Okafor beside him."],
    30: ["That night Elena climbed the steps alone, relit the lamp with her own hands, and wrote two words in the logbook: Light restored."],
}

# Which chapters each named person appears in beyond the background cast, so the "who's where" questions have answers.
CAST = {"Crane": [9, 10, 13, 16, 19, 21, 22, 25, 27, 28, 29], "Okafor": [12, 15, 20, 24, 26, 28, 29]}
CAST_LINES = {
    "Crane": ["Crane was at the end of the bar again, a glass he never drank from at his elbow.",
              "Crane asked Marek, too casually, whether the lighthouse was still kept by hand.",
              "Crane's grey coat was the only dry thing on the quay."],
    "Okafor": ["Okafor wrote everything down in a small black notebook and said very little.",
               "Okafor asked to see the lifeboat shed's records going back two years.",
               "Okafor stood on the harbour wall with binoculars, looking out towards the Sker Bank."],
}


def paragraph(rng, names):
    a, b = rng.sample(names, 2)
    parts = [f"{rng.choice(WEATHER)}.", f"{a} {rng.choice(DOING)} by {rng.choice(PLACES)}.", rng.choice(SENSE),
             rng.choice(TALK).format(a=a, b=b), rng.choice(THOUGHT).format(a=a), f"{b} {rng.choice(DOING)}.", rng.choice(SENSE)]
    rng.shuffle(parts)
    return " ".join(parts[: rng.randint(5, 7)])


def book():
    rng = random.Random(1987)
    chapters = []
    for n in range(1, 31):
        here = [p for p, chs in CAST.items() if n in chs]
        names = PEOPLE + here
        paras = [paragraph(rng, names) for _ in range(rng.randint(30, 34))]
        for p in here:
            for line in rng.sample(CAST_LINES[p], 2):
                paras.insert(rng.randint(1, len(paras) - 1), line)
        for k, fact in enumerate(FACTS.get(n, [])):
            paras.insert(len(paras) // 2 + k * 3, fact)
        chapters.append(f"Chapter {n}\n\n" + "\n\n".join(paras))
    return "The Saltmarsh Light\n\n" + "\n\n\n".join(chapters) + "\n"


if __name__ == "__main__":
    text = book()
    print(f"{len(text.split()):,} words, {len(text):,} characters")
