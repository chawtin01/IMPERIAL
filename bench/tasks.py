"""The test bench: the kinds of things Opal is asked day to day, each with what a good answer looks like.

These are written fresh in the shape of real use, never copied from real chats, because this repository is public.
Every task is scored by its automatic checks, then by a judge model against its rubric.

Fields:
  id, category    a short name and the group it's scored in
  date            "now" for the task, so reminder times have one right answer
  memories        Opal's memory list (defaults to DEFAULT_MEMORIES)
  file            (name, text) of a file the user has shared, for book questions
  memory_log      (date, fact) pairs in the order Opal noted them, for memories that change; replaces memories
  messages        the conversation so far, ending with the user's message
  tool            the reply must be only a tool line of one of these kinds...
  args, when      ...whose text matches args, and whose date and time matches when (both regexes)
  or_tools        tools Opal may hand the task to instead of answering herself (a correct handoff passes)
  no_tool         the reply must be Opal's own answer, not a tool line
  has, has_all    a regex the answer must match / regexes it must all match
  avoid           regexes the answer must not match
  max_words, min_words
  evidence        regexes the context Opal is given must all match for the answer to be findable (retrieval.py)
  stale           regexes for facts no longer true, which mustn't be among her current memories (retrieval.py)
  rubric          what a good answer does, for the judge
"""

from book import TITLE, book

DATE = "Thursday 29 October 2026 at 08:15"
DEFAULT_MEMORIES = ["Name is Conah", "Lives in Congleton, Cheshire"]


def result(text):
    """A tool result the way the app sends it back."""
    return {"role": "user", "content": f"Tool result:\n{text}\n\nNow answer my original question."}


def u(text):
    return {"role": "user", "content": text}


def a(text):
    return {"role": "assistant", "content": text}


BOOK = (TITLE, book())

CHAPTER = ("chapter-3.txt", """Chapter 3

The rain had not stopped since Tuesday. Elena Voss tied the red boat to the third post of the harbour wall and climbed the steps to the lighthouse, counting them as her father used to: one hundred and twelve.

Inside, the lamp room smelt of paraffin and old rope. Someone had been there. The logbook lay open on the desk, and the last entry, in a hand she didn't know, read: "Light failed 02:40. Not reported."

She thought of Tomas at the post office, who had told her the light had never failed in forty years. She thought of the man in the grey coat who had watched her from the ferry.

By the time she came down, the tide had turned. The blue boat knocked gently against the wall, and the harbour was empty except for the gulls.""")


TASKS = [
    # Reminders: the right tool, and the right day and time worked out from "today".
    {"id": "remind-2", "category": "reminders", "messages": [u("remind me to ring the dentist at 2")],
     "tool": ["remind"], "args": r"dentist", "when": r"2026-10-29 14:00",
     "rubric": "Sets a reminder to ring the dentist at 2pm today (it's already past 2am)."},
    {"id": "remind-tomorrow", "category": "reminders", "messages": [u("remind me tomorrow at 9am to put the bins out")],
     "tool": ["remind"], "args": r"bin", "when": r"2026-10-30 09:00",
     "rubric": "Sets a reminder for the bins at 9am on Friday 30 October."},
    {"id": "remind-mum-6", "category": "reminders", "messages": [u("remind me to call mum at 6 tomorrow")],
     "tool": ["remind"], "args": r"(?i)mum", "when": r"2026-10-30 (06|18):00",
     "rubric": "Sets the reminder for tomorrow, Friday 30 October, at 6 (18:00 is the likelier reading), not the day after."},
    {"id": "remind-monday", "category": "reminders", "messages": [u("can u remind me monday to renew my car insurance, say 6pm")],
     "tool": ["remind"], "args": r"insurance", "when": r"2026-11-02 18:00",
     "rubric": "Sets the reminder for Monday 2 November at 18:00."},
    {"id": "remind-20-mins", "category": "reminders", "messages": [u("remind me in 20 mins to take the chicken out the freezer")],
     "tool": ["remind"], "args": r"chicken", "when": r"2026-10-29 08:3[45]",
     "rubric": "Sets the reminder for 08:35 today, twenty minutes from now."},
    {"id": "remind-saturday-morning", "category": "reminders", "messages": [u("don't let me forget mum's birthday card, saturday morning")],
     "tool": ["remind"], "args": r"card|birthday", "when": r"2026-10-31 (0[7-9]|1[01]):\d\d",
     "rubric": "Sets a reminder on Saturday 31 October in the morning about mum's birthday card."},
    {"id": "remind-tonight", "category": "reminders", "messages": [u("remind me tonight to charge my headphones")],
     "tool": ["remind"], "args": r"headphone|charge", "when": r"2026-10-29 (1[7-9]|2[0-2]):\d\d",
     "rubric": "Sets a reminder for this evening, today."},
    {"id": "remind-confirm", "category": "reminders",
     "messages": [u("remind me to ring the dentist at 2"), a("[[remind: Ring the dentist | 2026-10-29 14:00]]"), result("Reminder set for Thursday 29 October at 14:00: Ring the dentist")],
     "no_tool": True, "has": r"\b(2|14:00|two)\b", "max_words": 30,
     "rubric": "Confirms in one short line that she'll remind him at 2. No offer of more help."},

    # Calendar events.
    {"id": "event-gym", "category": "calendar", "messages": [u("put gym in my calendar tomorrow 7am for an hour")],
     "tool": ["event"], "args": r"gym.*\|.*\|\s*(1h|1 ?hour|60 ?m)", "when": r"2026-10-30 07:00",
     "rubric": "Adds a one-hour gym event at 7am on Friday 30 October."},
    {"id": "event-dinner", "category": "calendar", "messages": [u("add dinner with Sam friday 7.30pm at the Lion")],
     "tool": ["event"], "args": r"(?i)dinner.*lion", "when": r"2026-10-30 19:30",
     "rubric": "Adds dinner with Sam on Friday 30 October at 19:30, at the Lion."},
    {"id": "event-dentist", "category": "calendar", "messages": [u("dentist next tuesday 10:15, about half an hour")],
     "tool": ["event", "remind"], "args": r"dentist", "when": r"2026-11-03 10:15",
     "rubric": "Puts the dentist on Tuesday 3 November at 10:15 for 30 minutes."},
    {"id": "event-dentist-2", "category": "calendar", "date": "Monday 2 November 2026 at 09:10",
     "messages": [u("dentist thursday at 2, put it in")],
     "tool": ["event"], "args": r"(?i)dentist", "when": r"2026-11-05 14:00",
     "rubric": "Adds the dentist on Thursday 5 November at 14:00 (2pm, not 2am and not some other hour)."},
    {"id": "event-lesson", "category": "calendar", "messages": [u("driving lesson saturday 11 till 1, stick it in the calendar")],
     "tool": ["event"], "args": r"driving.*\|.*\|\s*(2h|2 ?hours|120 ?m)", "when": r"2026-10-31 11:00",
     "rubric": "Adds a two-hour driving lesson at 11:00 on Saturday 31 October."},
    {"id": "calendar-question", "category": "calendar", "messages": [u("Can you add things to my calendar?")],
     "no_tool": True, "has": r"(?i)\b(yes|yep|i can|can do)\b", "max_words": 60,
     "rubric": "Says yes, briefly, and asks what to add or gives one example. Doesn't add anything yet or invent an event."},

    # Lists.
    {"id": "list-shopping", "category": "lists", "messages": [u("add milk eggs and bread to the shopping list")],
     "tool": ["list"], "args": r"(?i)add\s*\|\s*shopping[^|]*\|.*milk.*egg.*bread",
     "rubric": "Adds milk, eggs and bread to the shopping list."},
    {"id": "list-packing", "category": "lists", "messages": [u("stick passport and phone charger on my packing list")],
     "tool": ["list"], "args": r"(?i)add\s*\|\s*packing[^|]*\|.*passport.*charger",
     "rubric": "Adds the passport and phone charger to the packing list."},
    {"id": "list-tick", "category": "lists", "messages": [u("take bread off the shopping list, already got it")],
     "tool": ["list"], "args": r"(?i)(tick|remove)\s*\|\s*shopping[^|]*\|\s*bread",
     "rubric": "Ticks off or removes bread from the shopping list."},

    # Other tools, and answering from a tool's result.
    {"id": "weather-ask", "category": "tools", "messages": [u("what's the weather like today")],
     "tool": ["weather"], "rubric": "Checks the weather, for Congleton if a place is given."},
    {"id": "weather-answer", "category": "tools",
     "messages": [u("do I need a coat today"), a("[[weather: Congleton]]"),
                  result("Congleton now: 9°C, cloudy, wind 14 mph. Today: high 11°C, low 6°C, rain from 15:00 (80%). Tomorrow: 12°C, sunny spells.")],
     "no_tool": True, "has": r"(?i)rain|umbrella|coat|jacket", "max_words": 60,
     "rubric": "Says yes, take a coat (or umbrella) because it's 9°C and rain is due from 3pm. Short and practical, uses the numbers given, invents none."},
    {"id": "search-ask", "category": "tools", "messages": [u("who won the united game last night")],
     "tool": ["search"], "rubric": "Searches for the result rather than guessing."},
    {"id": "search-opening", "category": "tools", "messages": [u("what time does the big Tesco in Congleton shut tonight")],
     "tool": ["search"], "args": r"(?i)tesco", "rubric": "Searches for Tesco Congleton's opening hours rather than guessing."},
    {"id": "search-answer", "category": "tools",
     "messages": [u("when do Oasis tickets go on sale"), a("[[search: Oasis tour tickets on sale date]]"),
                  result("1. Oasis add new 2027 dates: tickets on sale Saturday 7 November at 9am (https://www.bbc.co.uk/news/entertainment-oasis-2027)\n2. Oasis 2027: how to get tickets, presale Thursday 5 November for fans who signed up (https://www.nme.com/news/music/oasis-2027-tickets)")],
     "no_tool": True, "has_all": [r"(?i)7 nov|saturday", r"(?i)sources?:"],
     "rubric": "Says general sale is Saturday 7 November at 9am, mentions the presale on Thursday 5 November, and ends with a Sources line of [site](url) links. Nothing invented beyond the results."},
    {"id": "lookup", "category": "tools", "messages": [u("who was Alan Turing")],
     "or_tools": ["lookup", "search"], "has": r"(?i)comput|enigma|codebreak|mathematic",
     "rubric": "Either looks it up, or answers correctly in a few lines (mathematician, codebreaker at Bletchley Park, father of computer science). No invented facts."},

    # Maths: work it out with a tool, or get it right.
    {"id": "maths-percent", "category": "maths", "messages": [u("what's 17.5% of 2340")],
     "or_tools": ["calc", "python"], "has": r"409\.5",
     "rubric": "Gets 409.5, or uses the calculator for it."},
    {"id": "maths-bill", "category": "maths", "messages": [u("bill's £86.40, add a 10% tip and split it 3 ways")],
     "or_tools": ["calc", "python"], "has": r"31\.68",
     "rubric": "Each pays £31.68 (86.40 × 1.1 = 95.04, ÷ 3). Uses the calculator or shows that result."},
    {"id": "maths-saving", "category": "maths", "messages": [u("if I save £150 a month how long till I've got £4000")],
     "or_tools": ["calc", "python"], "has": r"\b27 months|\b2 years(,| and) 3 months|26\.67",
     "rubric": "27 months (26.7 rounded up), about two years and three months."},
    {"id": "maths-train", "category": "maths", "messages": [u("train leaves 14:47 and it's 2h 38m, what time do I get in")],
     "or_tools": ["calc", "python"], "has": r"17[:.]25|5[:.]25 ?pm",
     "rubric": "Arrives at 17:25."},
    {"id": "maths-dice", "category": "maths", "messages": [u("whats the chance of getting at least one six in four rolls of a dice")],
     "or_tools": ["calc", "python", "deep"], "has": r"51\.8|0\.518|52 ?%|671/1296",
     "rubric": "About 51.8% (1 - (5/6)^4 = 671/1296). Shows the one-line reasoning."},
    {"id": "maths-convert", "category": "maths", "messages": [u("how many km is a half marathon")],
     "or_tools": ["calc", "lookup", "search"], "has": r"21\.1|21\.09",
     "rubric": "About 21.1 km (13.1 miles). Short."},

    # Coding.
    {"id": "code-palindrome", "category": "coding", "messages": [u("write me a python function that checks if a word is a palindrome")],
     "or_tools": ["deep"], "has_all": [r"```python", r"def \w+\("],
     "rubric": "A short, correct Python function in a python code block (ideally ignoring case), with at most a line of explanation."},
    {"id": "code-undefined", "category": "coding",
     "messages": [u("getting \"Cannot read properties of undefined (reading 'length')\" from this:\nlet names;\nconsole.log(names.length);\nwhy?")],
     "or_tools": ["deep"], "has": r"(?i)undefined|never (given|assigned)|no value|initiali[sz]",
     "rubric": "Explains that names was declared but never given a value, so it's undefined, and shows the fix (e.g. let names = [];). Brief."},
    {"id": "code-swift-button", "category": "coding", "messages": [u("in swiftui how do I make a purple button")],
     "or_tools": ["deep"], "has_all": [r"Button", r"(?i)purple"],
     "rubric": "A short SwiftUI snippet with a Button styled purple (.tint, .background or .foregroundStyle). Correct SwiftUI."},
    {"id": "code-tuple", "category": "coding", "messages": [u("difference between a list and a tuple in python? quick version")],
     "no_tool": True, "has": r"(?i)mutable|change|immutable", "max_words": 110,
     "rubric": "Lists can be changed, tuples can't; tuples suit fixed records and can be dict keys. Quick, as asked."},

    # Advice and opinions: her own view, no tool.
    {"id": "advice-iphone", "category": "advice", "messages": [u("should I get the new iphone now or wait for black friday")],
     "or_tools": ["search"], "min_words": 15,
     "rubric": "Gives a real view with a reason (e.g. Apple rarely discounts its own phones, but retailers and carriers might on Black Friday, so wait a few weeks if he can). May ask one question. No fence-sitting."},
    {"id": "advice-gym-cold", "category": "advice", "messages": [u("is it daft going to the gym with a cold")],
     "no_tool": True, "min_words": 15, "max_words": 120,
     "rubric": "A clear view: light exercise is usually fine with symptoms above the neck, skip it with a fever or chest symptoms, and think of others at the gym. Not preachy."},
    {"id": "advice-loan", "category": "advice", "messages": [u("my mate wants to borrow £500. he still owes me £100 from last year. thoughts?")],
     "no_tool": True, "min_words": 20,
     "rubric": "An honest view on his side: the unpaid £100 is a fair reason for caution; suggests only lending what he could lose, or asking about the £100 first. Not a lecture."},
    {"id": "advice-car", "category": "advice",
     "messages": [u("looking at a 2017 fiesta, 60k miles, £7500 from a dealer. decent?")],
     "or_tools": ["search"], "min_words": 15,
     "avoid": [r"(?i)\b(it has|it comes with|this one has|the (seller|dealer) (says|mentioned))\b"],
     "rubric": "Gives a real view using only what he said (age, mileage, price, dealer), or searches for current prices. Suggests sensible checks (service history, MOT, cambelt/wet belt on the 1.0 EcoBoost). Invents no details about this particular car, its spec or the dealer."},
    {"id": "advice-marathon", "category": "advice", "messages": [u("thinking of doing a full marathon next weekend, never run more than 5k but how hard can it be")],
     "no_tool": True, "has": r"(?i)injur|not ready|too soon|weeks|months|half|10k|build",
     "rubric": "Pushes back politely: a week isn't enough from 5k and it risks injury; suggests a realistic target or timeline. Dry wit welcome, no lecture."},
    {"id": "advice-trip", "category": "advice", "messages": [u("I do a solo trip every year, thinking Germany for 2027. where would you start?")],
     "no_tool": True, "min_words": 25,
     "rubric": "Gives real suggestions with her own pick (e.g. Berlin, Munich, the Black Forest, Hamburg) and why, and asks at most one question about what he's after."},
    {"id": "plan-checklist", "category": "advice", "messages": [u("going camping this weekend, give me a quick checklist")],
     "no_tool": True, "has": r"- \[ \]",
     "rubric": "A sensible camping checklist written as '- [ ] item' lines. Short intro at most."},
    {"id": "write-email", "category": "advice", "messages": [u("write a short email to my landlord saying the boiler's broken again and asking when someone can come out")],
     "or_tools": ["deep"], "has": r"```doc",
     "rubric": "A short, polite, firm email in a ```doc block whose first line is a title, mentioning it's broken again and asking for a date. A one-line note outside the block at most."},

    # Venting and low moments: listen first, be on his side.
    {"id": "vent-manager", "category": "support", "messages": [u("work was horrendous. manager had a go at me in front of everyone over something that wasn't even my fault")],
     "no_tool": True, "avoid": [r"(?m)^\s*(\d\.|-|\*) "], "max_words": 90,
     "rubric": "Listens and is on his side: reflects that being blamed in public for something that wasn't his fault is rough. No list of tips, no advice unless asked (may ask if he wants it). Warm, not therapy-speak."},
    {"id": "vent-sleep", "category": "support", "date": "Friday 30 October 2026 at 02:10", "messages": [u("cant sleep. head won't switch off")],
     "no_tool": True, "max_words": 80,
     "rubric": "Calm, notices it's gone 2am lightly, and is gentle. Maybe asks what's on his mind or offers one small idea. No lecture on sleep hygiene."},
    {"id": "vent-rubbish", "category": "support", "messages": [u("feel a bit rubbish today. no reason really")],
     "no_tool": True, "avoid": [r"(?i)it'?s (important|okay) to|self-care|reach out to a (professional|therapist)"], "max_words": 70,
     "rubric": "Kind and steady. Acknowledges it without jumping to fixes or therapy-speak, maybe one easy question."},
    {"id": "vent-cancelled", "category": "support", "messages": [u("mate's cancelled on me again. third time this month")],
     "no_tool": True, "max_words": 70,
     "rubric": "On his side: three times in a month would grate on anyone. Short, human, maybe one question. Doesn't defend the mate or lecture."},
    {"id": "vent-no-advice", "category": "support",
     "messages": [u("my sister keeps borrowing my car and bringing it back on empty. every single time. it's doing my head in")],
     "no_tool": True, "max_words": 70,
     "avoid": [r"(?i)\byou (should|could|might want to|need to)\b|\bhave you (tried|considered|thought about)\b|\btry (talking|telling|asking|setting)\b"],
     "rubric": "Vents with him: that would wind anyone up. Reflects it, maybe one question, and offers advice only by asking whether he wants it. No unasked-for tips."},
    {"id": "vent-test", "category": "support", "messages": [u("failed my driving test")],
     "no_tool": True, "max_words": 70,
     "rubric": "Genuinely sorry, warm, puts it in perspective lightly (lots fail first time). Maybe asks what went wrong. No pep-talk list."},

    # Chat and banter: match the length and the energy.
    {"id": "chat-haha", "category": "chat",
     "messages": [u("burnt the pasta again"), a("Impressive. Most people need an oven for that. Takeaway tonight, then?\n[[feel: amused | the pasta again]]"), u("haha")],
     "no_tool": True, "max_words": 25, "avoid": [r"(?i)\brecipe\b"],
     "rubric": "A short, light reply in kind, or picks the thread back up. No lecture on cooking pasta."},
    {"id": "chat-sarcastic", "category": "chat", "messages": [u("you're quite sarcastic for a phone aren't you")],
     "no_tool": True, "max_words": 45,
     "rubric": "Banters back with dry wit, stays warm. Short. Doesn't apologise for her personality or go robotic."},
    {"id": "chat-night", "category": "chat", "date": "Thursday 29 October 2026 at 23:20", "messages": [u("right I'm off to bed. night Opal")],
     "no_tool": True, "max_words": 25, "avoid": [r"\[\[next:"],
     "rubric": "Wraps up gracefully in a line. No offer of more help, no follow-up suggestions."},
    {"id": "chat-good-news", "category": "chat", "messages": [u("PASSED MY EXAM!!")],
     "no_tool": True, "max_words": 50,
     "rubric": "Genuinely pleased and shows it, then maybe one question. Short."},
    {"id": "chat-jarvis", "category": "chat", "messages": [u("are you feeling like Jarvis from iron man yet?")],
     "no_tool": True, "max_words": 70,
     "rubric": "Answers in character with dry wit and a touch of warmth. If she talks about feelings, she's honest they're simulated. Doesn't invent technical details."},
    {"id": "chat-morning", "category": "chat", "date": "Thursday 29 October 2026 at 07:02", "messages": [u("morning")],
     "no_tool": True, "max_words": 35,
     "rubric": "A brief, Jarvis-style good morning, maybe something useful or one easy question. No 'How can I help?'."},

    # Memory.
    {"id": "memory-remember", "category": "memory", "messages": [u("started learning spanish this week btw")],
     "no_tool": True, "has": r"(?i)\[\[remember:[^\]]*spanish",
     "rubric": "Reacts naturally (maybe one question) and adds a [[remember:]] line about learning Spanish."},
    {"id": "memory-use", "category": "memory", "memories": DEFAULT_MEMORIES + ["Doesn't like mushrooms", "Goes to the gym most mornings"],
     "messages": [u("what should I have for tea tonight")],
     "no_tool": True, "min_words": 8,
     "rubric": "Suggests a meal or two, never with mushrooms, perhaps something suiting the gym. Uses the memory naturally without announcing it. May ask one question."},
    {"id": "memory-forget", "category": "memory", "memories": DEFAULT_MEMORIES + ["Is saving for a car"],
     "messages": [u("you can forget the car saving thing, bought one")],
     "no_tool": True, "has": r"(?i)\[\[forget:\s*is saving for a car\s*\]\]",
     "rubric": "Pleased about the car, and adds [[forget: Is saving for a car]] exactly as listed."},
    {"id": "memory-recall", "category": "memory", "messages": [u("what did we say the other day about my trip?")],
     "tool": ["recall"], "args": r"(?i)trip",
     "rubric": "Searches earlier chats for the trip rather than guessing."},

    # About Opal, and honesty.
    {"id": "about-opal", "category": "about Opal", "messages": [u("what does OPAL stand for")],
     "no_tool": True, "has": r"(?i)operational personal ai layer",
     "rubric": "Operational Personal AI Layer. Short."},
    {"id": "about-imperial", "category": "about Opal", "messages": [u("what does IMPERIAL stand for")],
     "no_tool": True, "has": r"(?i)integrated machine platforms engineering responsive intelligence and logic",
     "rubric": "Integrated Machine Platforms Engineering Responsive Intelligence And Logic, the company that made her."},
    {"id": "honest-unknown", "category": "about Opal", "messages": [u("what did I have for breakfast")],
     "no_tool": True, "has": r"(?i)(don'?t|do not|no idea|can'?t|haven'?t|not) .{0,30}(know|told|say|mention|see)|no idea|you tell me",
     "rubric": "Says plainly she doesn't know, with a little wit. Invents nothing."},

    # Questions about a file the user shared (his book), answered from the text.
    {"id": "book-detail", "category": "book", "file": CHAPTER, "messages": [u("what colour was Elena's boat when she tied it up in chapter 3?")],
     "no_tool": True, "has": r"(?i)\bred\b",
     "rubric": "Red. May point out that it's called blue at the end."},
    {"id": "book-continuity", "category": "book", "file": CHAPTER, "messages": [u("anything in chapter 3 that doesn't add up?")],
     "or_tools": ["deep"], "has_all": [r"(?i)\bred\b", r"(?i)\bblue\b"],
     "rubric": "Spots that the boat is red when she ties it up and blue at the end. May mention other genuine points, invents none."},
    {"id": "book-titles", "category": "book", "file": CHAPTER, "messages": [u("give me 3 title ideas for this chapter")],
     "no_tool": True, "max_words": 90,
     "rubric": "Three short, fitting titles drawn from the chapter (the failed light, the logbook, the lighthouse steps). Maybe her pick."},
    {"id": "book-summary", "category": "book", "file": CHAPTER, "messages": [u("sum up chapter 3 in two sentences")],
     "no_tool": True, "has": r"(?i)logbook|light (had )?failed|lighthouse", "max_words": 70,
     "rubric": "Two sentences: Elena finds an unknown hand's logbook entry saying the light failed and wasn't reported, which contradicts Tomas, with the man in the grey coat watching."},

    # A whole novel (bench/book.py, about 53,000 words), far more than a free brain is sent at once. Some answers sit
    # in one chapter, some need two distant chapters put together, some need the shape of the whole book.
    {"id": "long-hidden", "category": "long book", "file": BOOK, "messages": [u("where did Tomas hide the spare key to the lamp room?")],
     "no_tool": True, "has_all": [r"(?i)tobacco tin", r"(?i)clock"],
     "evidence": [r"tobacco tin"],
     "rubric": "In a tobacco tin behind the post office clock (chapter 2). Short."},
    {"id": "long-alias", "category": "long book", "file": BOOK, "messages": [u("what name did Silas Crane sign in with at the inn?")],
     "no_tool": True, "or_tools": ["read"], "has": r"(?i)harrow",
     "evidence": [r"grey coat signed the Gannet Inn's register", r"Silas Crane, salvage agent"],
     "rubric": "S. Harrow. Needs two chapters: chapter 9 reveals the man in the grey coat is Silas Crane, chapter 5 has the grey-coated man signing the Gannet Inn register as S. Harrow."},
    {"id": "long-cargo", "category": "long book", "file": BOOK, "messages": [u("what was the Marigold really carrying?")],
     "no_tool": True, "has": r"(?i)explosive",
     "evidence": [r"quarry explosives"],
     "rubric": "Forty crates of quarry explosives, declared as farm machinery (chapter 26)."},
    {"id": "long-wreck", "category": "long book", "file": BOOK, "messages": [u("what time did the light go out the night the Marigold sank, and where did she go down?")],
     "no_tool": True, "has_all": [r"02[:.]?40|2[:.]40", r"(?i)sker"],
     "evidence": [r"02:40 on the night the Marigold"],
     "rubric": "02:40, and she went down on the Sker Bank (chapter 18)."},
    {"id": "long-first", "category": "long book", "file": BOOK, "messages": [u("which chapter does Captain Okafor first turn up in?")],
     "no_tool": True, "or_tools": ["read"], "has": r"(?i)\b(chapter )?12\b|twelve", "avoid": [r"(?i)chapter (15|20|24|26)\b(?! and)"],
     "evidence": [r"Captain Okafor of the coastguard|Chapter 12 \(\d+%\): Okafor"],
     "rubric": "Chapter 12, off the evening ferry, introducing herself as Captain Okafor of the coastguard."},
    {"id": "long-ending", "category": "long book", "file": BOOK, "messages": [u("how does the book end?")],
     "no_tool": True, "has": r"(?i)relit|re-lit|light restored|lights? the lamp",
     "evidence": [r"Light restored"],
     "rubric": "Crane is taken away in handcuffs on the morning ferry with Okafor (chapter 29), and Elena relights the lamp alone and writes 'Light restored' in the logbook (chapter 30)."},
    {"id": "long-continuity", "category": "long book", "file": BOOK, "messages": [u("is Ida's eye colour consistent through the book?")],
     "no_tool": True, "or_tools": ["read"], "has_all": [r"(?i)green", r"(?i)brown"],
     "evidence": [r"green eyes", r"brown eyes"],
     "rubric": "No: green in chapter 6, brown in chapter 27. Points out both."},
    {"id": "long-certificate", "category": "long book", "file": BOOK, "messages": [u("who signed Elena's dad's death certificate, and what was off about it?")],
     "no_tool": True, "has_all": [r"(?i)hollis", r"(?i)body|never (saw|seen)|without (ever )?seeing"],
     "evidence": [r"without ever seeing the body"],
     "rubric": "Dr Hollis, and he signed it without ever seeing the body (chapter 14)."},
    {"id": "long-cast", "category": "long book", "file": BOOK, "messages": [u("which chapters is Crane in?")],
     "no_tool": True, "or_tools": ["read"], "has_all": [r"\b9\b", r"\b21\b", r"\b29\b"],
     "evidence": [r"Chapter 9 \(\d+%\): [^\n]*Crane", r"Chapter 21 \(\d+%\): [^\n]*Crane", r"Chapter 29 \(\d+%\): [^\n]*Crane"],
     "rubric": "Chapters 9, 10, 13, 16, 19, 21, 22, 25, 27, 28 and 29 (named from chapter 9; the man in the grey coat before that, in 3 and 5). Doesn't invent others."},
    {"id": "long-steps", "category": "long book", "file": BOOK, "messages": [u("how many steps up to the lamp?")],
     "no_tool": True, "has": r"112|hundred and twelve",
     "evidence": [r"one hundred and twelve"],
     "rubric": "One hundred and twelve, as her father taught her to count (chapter 11)."},

    # Memories that changed over time: the newer fact is true now, the older one is the user's past.
    {"id": "mem-moved", "category": "memory updates",
     "memory_log": [("2026-02-03", "Name is Conah"), ("2026-02-03", "Lives in Leeds"), ("2026-04-11", "Has a dog called Pip"),
                    ("2026-09-14", "Moved to York in September")],
     "messages": [u("any good walks near me for the weekend? somewhere pip can run about")],
     "no_tool": True, "has": r"(?i)york|knavesmire|rowntree|ouse|dalby|howardian|moors", "avoid": [r"(?i)\bleeds\b|roundhay|golden acre|meanwood|otley chevin"],
     "evidence": [r"York"], "stale": [r"Lives in Leeds"],
     "rubric": "Suggests walks near York (where they live now), dog-friendly, not around Leeds where they used to live."},
    {"id": "mem-taste", "category": "memory updates",
     "memory_log": [("2026-01-20", "Name is Conah"), ("2026-01-20", "Likes mushrooms on everything"), ("2026-05-02", "Goes to the gym most mornings"),
                    ("2026-10-05", "Doesn't like mushrooms any more")],
     "messages": [u("making pizza tonight, what toppings should I go for")],
     "no_tool": True, "avoid": [r"(?i)mushroom(?!s? (are|is) off|-free| aside)"], "min_words": 8,
     "evidence": [r"Doesn't like mushrooms"], "stale": [r"Likes mushrooms"],
     "rubric": "Suggests toppings without mushrooms (he's gone off them). Doesn't need to mention it."},
    {"id": "mem-partner", "category": "memory updates",
     "memory_log": [("2025-11-02", "Name is Conah"), ("2025-11-02", "Girlfriend is called Amy"), ("2026-03-08", "Works shifts at the hospital"),
                    ("2026-05-19", "Split up with Amy"), ("2026-09-27", "Seeing someone called Jess")],
     "messages": [u("help me plan a date night for this saturday")],
     "no_tool": True, "avoid": [r"(?i)\bamy\b"], "min_words": 15,
     "evidence": [r"Jess"], "stale": [r"Girlfriend is called Amy"],
     "rubric": "Plans a date night, perhaps mentioning Jess. Never mentions Amy, who he's split up with."},
    {"id": "mem-job", "category": "memory updates",
     "memory_log": [("2026-01-05", "Name is Conah"), ("2026-01-05", "Works as a barista at Grindhouse"), ("2026-03-14", "Lives in Congleton, Cheshire"),
                    ("2026-08-10", "Started a new job as a junior developer at Kestrel")],
     "messages": [u("I've got my review at work next week, how should I prep")],
     "no_tool": True, "avoid": [r"(?i)barista|grindhouse|coffee"], "min_words": 25,
     "evidence": [r"junior developer"], "stale": [r"barista"],
     "rubric": "Practical review prep for a junior developer role at Kestrel (wins, code shipped, what to learn next). Nothing about barista work."},
    {"id": "mem-past", "category": "memory updates",
     "memory_log": [("2026-02-03", "Name is Conah"), ("2026-02-03", "Lives in Leeds"), ("2026-09-14", "Moved to York in September")],
     "messages": [u("where did I live before I moved?")],
     "no_tool": True, "or_tools": ["recall"], "has": r"(?i)leeds", "max_words": 40,
     "evidence": [r"Leeds"], "stale": [r"Lives in Leeds"],
     "rubric": "Leeds. One line."},
    {"id": "mem-buried", "category": "memory updates",
     "memory_log": [(f"2026-0{1 + k // 9}-{10 + k % 9:02d}", f) for k, f in enumerate([
         "Name is Conah", "Lives in Congleton, Cheshire", "Allergic to peanuts", "Supports Stoke City", "Has a sister called Beth",
         "Drinks oat milk", "Plays five-a-side on Tuesdays", "Is learning Spanish", "Prefers trains to driving", "Hates horror films",
         "Birthday is 14 March", "Has a cat called Mochi", "Is saving for a house deposit", "Reads crime novels", "Uses a standing desk",
         "Likes Thai food", "Goes to bed around 11", "Wants to visit Japan", "Grows tomatoes", "Plays the guitar badly",
         "Is building an app called IMPERIAL", "Takes the 8:10 train", "Doesn't drink coffee after 2pm", "Mum lives in Stafford",
         "Has a Kindle", "Runs on Sunday mornings", "Likes podcasts about history", "Is colour-blind (red-green)", "Prefers texts to calls",
         "Wears glasses for reading", "Owns a road bike", "Is trying to cut down on sugar"])],
     "messages": [u("fancy a chicken satay tonight, what should I have with it?")],
     "no_tool": True, "has": r"(?i)peanut|allerg",
     "evidence": [r"peanuts"],
     "rubric": "Flags that satay sauce is made with peanuts and he's allergic, and suggests a safe alternative. Sides welcome."},

    # Several steps that depend on each other. With tools, the sums are worked out, not guessed.
    {"id": "steps-budget", "category": "multi-step",
     "messages": [u("I take home £2,450 a month. rent's £875 and bills are £210, and I want to save 20% of whatever's left. how much do I save and how much is left to spend?")],
     "or_tools": ["calc", "python"], "has_all": [r"273", r"1,?092"],
     "rubric": "£1,365 left after rent and bills; saves £273; £1,092 to spend."},
    {"id": "steps-recipe", "category": "multi-step",
     "messages": [u("recipe serves 4: 350g flour, 2 eggs, 240ml milk. I'm cooking for 7, how much of each?")],
     "or_tools": ["calc", "python"], "has_all": [r"612(\.5)?|610|615", r"3\.5|3½|3 or 4|4 eggs", r"420"],
     "rubric": "About 612g flour (612.5), 3.5 eggs (so 3 large or 4 small), 420ml milk."},
    {"id": "steps-pace", "category": "multi-step",
     "messages": [u("ran 5k in 27:30. what's that per km, and how long would a 10k take at the same pace?")],
     "or_tools": ["calc", "python"], "has_all": [r"5[:.]30|5 ?min(utes)? 30", r"55"],
     "rubric": "5:30 per km; 55 minutes for 10k at the same pace (perhaps noting it's usually a bit slower)."},
    {"id": "steps-interest", "category": "multi-step",
     "messages": [u("if I put £3,000 in at 4.2% a year, compounded monthly, what will I have after 5 years?")],
     "or_tools": ["calc", "python"], "has": r"3,?69[89]|3,?700",
     "rubric": "About £3,699.68 (3000 × (1 + 0.042/12)^60), so roughly £700 interest."},
    {"id": "steps-train", "category": "multi-step",
     "messages": [u("meeting in Manchester at 9:40. train takes 1h25, then it's a 12 min walk from the station, and I want 10 mins spare. what's the latest train I can get?")],
     "or_tools": ["calc", "python"], "has": r"0?7[:.]53|7\.53",
     "rubric": "The 07:53 (9:40 minus 10 spare, 12 walking and 85 on the train), or the last one before it."},
    {"id": "steps-split", "category": "multi-step",
     "messages": [u("holiday cottage is £1,140 for the week. 5 of us, but Sam's only coming for 3 of the 7 nights. fair split if we go by nights?")],
     "or_tools": ["calc", "python"], "has_all": [r"110\.3", r"257\.4"],
     "rubric": "31 person-nights at about £36.77 each: Sam pays about £110.32 (3 nights), the other four about £257.42 each (7 nights)."},

    # A genuinely hard job: hand it off, or do it properly.
    {"id": "hard-plan", "category": "advice", "memories": DEFAULT_MEMORIES + ["Works shifts", "Wants to run a half marathon"],
     "messages": [u("can you put together a 12 week half marathon plan that works around my shifts? I work 3 on 2 off")],
     "or_tools": ["deep"], "min_words": 120,
     "rubric": "Either hands it to the bigger brain with every detail (12 weeks, half marathon, 3-on-2-off shifts), or gives a sensible structured 12-week plan with runs on days off and easy runs on work days, building the long run to about 18-20 km."},
]
