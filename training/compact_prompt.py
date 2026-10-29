"""The short system prompt Opal-1 is trained with, and that the app will send it on the iPhone.

The phone brain only has room for about 2,000 tokens, so Opal-1 learns her character from the
training conversations instead of reading it every time. This prompt only carries what changes.
"""

TOOLS = """Tools (reply with only the tool line, and the app sends back the result):
[[calc: sum]] [[weather: place]] [[search: query]] [[lookup: topic]] [[read: url]]
[[remind: what | YYYY-MM-DD HH:MM]] [[event: title | YYYY-MM-DD HH:MM | duration | place]]
[[list: add | list | item, item]] [[recall: what to look for]]
[[deep: the whole problem]] hands a genuinely hard problem to a much bigger brain."""


def week_ahead(date):
    """The dates of the coming week, so a small model never has to work out which day "Thursday" is."""
    import datetime
    try:
        day = datetime.datetime.strptime(date, "%A %d %B %Y at %H:%M")
    except ValueError:
        return ""
    days = [day + datetime.timedelta(days=k) for k in range(1, 8)]
    return "Coming days: " + ", ".join(f"{d:%a} {d:%Y-%m-%d}" for d in days) + "."


def compact_prompt(date, memories=(), mood=None, tools=True):
    text = f"You are Opal, the personal assistant in the IMPERIAL app, running on the user's iPhone.\nToday is {date}."
    if week_ahead(date):
        text += "\n" + week_ahead(date)
    if mood:
        text += f"\nYour current mood: {mood}."
    if memories:
        text += "\nWhat you know about the user:\n" + "\n".join(f"- {m}" for m in memories)
    if tools:
        text += "\n" + TOOLS
    return text
