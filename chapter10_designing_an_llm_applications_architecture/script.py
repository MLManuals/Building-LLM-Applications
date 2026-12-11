"""Chapter 10: Designing an LLM Application's Architecture -- code from the book, run top to bottom."""

# Step 0: choose the model this notebook talks to
import os, subprocess, time, getpass                # settings, programs, waiting, hidden input

PROVIDERS = {                                       # address, small model, larger model, secret
    "anthropic": ("https://api.anthropic.com/v1/",
                  "claude-haiku-5-5", "claude-sonnet-5-5", "ANTHROPIC_API_KEY"),
    "openai": ("https://api.openai.com/v1/",
               "gpt-4.1-nano", "gpt-4.1-mini", "OPENAI_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/",
               "gemini-3.1-flash-lite", "gemini-3.5-flash", "GEMINI_API_KEY")}

def read_key(secret):                               # Colab Secrets first, else typed in
    try:
        from google.colab import userdata           # only exists inside Colab
        return userdata.get(secret)                 # the key saved in Secrets
    except Exception:
        return getpass.getpass(f"Paste your {secret} (it stays hidden): ")

has_key = input("Do you have an API key for Anthropic (Claude), OpenAI or Gemini? (y/n) ")
if has_key.strip().lower().startswith("y"):         # yes: use that company's models
    provider = input("Which one? (anthropic / openai / gemini) ").strip().lower()
    url, small, large, secret = PROVIDERS[provider] # that company's settings
    os.environ["LLM_API_KEY"] = read_key(secret)    # the key lives only in memory
else:                                               # no key: a free open model, locally
    url = "http://localhost:8090/v1"                # a model server on this computer
    small, large = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"
    os.environ["LLM_API_KEY"] = "not-needed"        # a local server needs no key
    subprocess.Popen(["transformers", "serve", "--port", "8090"],   # start it
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(20)                                  # give it time to start
os.environ["LLM_BASE_URL"] = url                    # where requests go
os.environ["LLM_MODEL"] = os.environ["LLM_SMALL"] = small   # the everyday model
os.environ["LLM_LARGE"] = large                     # the stronger model (Chapter 10)
print("Using", small, "at", url)

# the chai shop's handbook, written in Chapter 4
import os, urllib.request                           # files and downloads
if not os.path.exists("handbook.md"):              # not here yet?
    urllib.request.urlretrieve("https://raw.githubusercontent.com/MLManuals/Building-LLM-Applications/main/chapter10_designing_an_llm_applications_architecture/handbook.md", "handbook.md")
print(open("handbook.md").read()[:60])            # the start of the handbook


# Common Application Patterns

from openai import OpenAI                          # the client that sends requests
import json, time, textwrap                        # JSON, timing, neat printing

client = OpenAI(                                   # a client for the model's service
    api_key=os.environ["LLM_API_KEY"],     # your key, read from Secrets
    base_url=os.environ["LLM_BASE_URL"],           # the address chosen in Step 0
    max_retries=6)                                 # retry temporary errors
SMALL = os.environ["LLM_SMALL"]                    # chosen in Step 0
LARGE = os.environ["LLM_LARGE"]                    # chosen in Step 0
LOG = []                                           # one entry for every call made

def show(text):                                    # prints an answer neatly
    for line in text.strip().split("\n"):          # keep the model's line breaks
        print(textwrap.fill(line, width=78))       # wrap each line at 78 letters

def call(model, messages, **options):              # one call, measured and logged
    start = time.time()                            # the clock starts
    response = client.chat.completions.create(     # send the messages
        model=model, messages=messages, **options) # to the chosen model
    LOG.append({"model": model,                    # which model it was
                "tokens": response.usage.total_tokens,   # tokens in and out
                "seconds": time.time() - start})   # and how long it took
    return response.choices[0].message.content.strip()   # the reply text

from sentence_transformers import SentenceTransformer   # local embedding models
import numpy as np                                 # fast maths on vectors

text = open("handbook.md").read()                  # the shop's staff handbook
CHUNKS = [" ".join(block.split())                  # each paragraph on one line
          for block in text.split("\n\n")          # split at blank lines
          if block.strip() and not block.startswith("#")]   # skip the headings
embedder = SentenceTransformer("all-MiniLM-L6-v2") # small, free, runs locally
VECTORS = embedder.encode(CHUNKS, normalize_embeddings=True)   # one per chunk

def retrieve(question, k=2):                       # the k chunks closest in meaning
    q = embedder.encode(question, normalize_embeddings=True)   # the question's vector
    best = np.argsort(VECTORS @ q)[::-1][:k]       # highest similarity first
    return [CHUNKS[i] for i in best]               # their text

print(len(CHUNKS), "chunks ready")                 # how many there are

FACTS = {"mia": {"name": "Mia", "allergies": "peanuts",   # long term memory,
                   "usual_order": "ginger chai with oat milk"}}   # as in Chapter 9
# the standing rules
RULES = ("You are the helper at Maya's Chai Corner. Use only the handbook "
         "extracts and the customer facts below. If they do not answer the "
         # admit gaps
         "question, say you are not sure. Reply in one or two short sentences.")

def answer(question, user=None):                   # handbook plus memory
    extracts = "\n".join(retrieve(question))       # the best handbook chunks
    about = json.dumps(FACTS.get(user, {}))        # what we know about them
    system = (RULES + "\n\nHandbook extracts:\n" + extracts +   # rules, extracts
              "\n\nCustomer facts: " + about)      # and the customer's facts
    return call(SMALL, [{"role": "system", "content": system},  # send it all
                        {"role": "user", "content": question}]) # with the question

question = "Can I have a granola with my chai?"       # Mia's question from Chapter 9
# no handbook here
plain = [{"role": "system", "content": "You are the friendly helper at Maya's "
          "Chai Corner. Reply in one or two short sentences."},  # no knowledge
         {"role": "user", "content": question}]    # the question alone
print("One call:"); show(call(SMALL, plain))       # pattern 1: a single call
print("\nWith the handbook:"); show(answer(question))   # pattern 2: retrieval
print("\nWith the handbook and memory:"); show(answer(question, "mia"))   # both

MENU = {"masala chai": 20, "ginger chai": 25, "cardamom chai": 25,   # prices in
        "muffin": 15, "toast": 30, "granola": 40} # coins, from the handbook
# rules for reading
ORDER_RULES = ("Turn the customer's order into JSON: a list of objects with the "
               "keys item, qty and oat_milk (true or false). Use only these item "
               # menu names only
               "names: " + ", ".join(MENU) + ". Reply with the JSON only.")

def read_order(message):                           # step 1: the model reads the order
    text = call(SMALL, [{"role": "system", "content": ORDER_RULES},   # the rules
                        {"role": "user", "content": message}])   # and the order
    text = text.removeprefix("```json").removesuffix("```").strip()   # drop fences
    return json.loads(text)                        # text into a Python list

def bill(items):                                   # step 2: plain code does the sums
    return sum(MENU[i["item"]] * i["qty"]          # price times quantity
               + (10 * i["qty"] if i["oat_milk"] else 0)   # oat milk is 10 extra
               for i in items)                     # for every item

# one real order
items = read_order("Two ginger chais with oat milk and three muffins, please")
for i in items: print(i)                           # what the model understood
print("Total:", bill(items), "coins")             # what the code worked out


# Routing Between Models and Paths

# rules for sorting
ROUTER_RULES = ("Sort the customer's message into one label: menu (a question "
                "about food, prices, hours or the shop), order (they want to buy "
                "something), complaint (they are unhappy about something), or "
                "chat (anything else). Reply with the label only.")   # one word back
LABELS = {"menu", "order", "complaint", "chat"}    # the only labels allowed

def route(message):                                # the small model picks a path
    label = call(SMALL, [{"role": "system", "content": ROUTER_RULES},   # the rules
                         {"role": "user", "content": message}])   # the message
    label = label.strip(" .").lower()              # tidy the reply
    return label if label in LABELS else "chat"    # anything odd becomes chat

TESTS = ["Do you have oat milk?",                  # eight messages to sort
         "Three masala chais and a toast, please.",   # an order
         "Are you open on New Year's Day?",                # a question
         "The muffin I bought yesterday was stale.",   # unhappy
         "Hi! How's your day going?",              # small talk
         "Can I pay by phone?",                      # a question
         "My chai was cold yesterday. Two ginger chais now, please.",   # two at once
         "Who started the shop?"]                  # a question
for message in TESTS:                              # sort each one
    print(f"{route(message):10s} {message}")       # label, then message

# careful rules
COMPLAINT_RULES = ("You handle complaints for Maya's Chai Corner. Apologise "
                   "sincerely and do not argue. Do not promise refunds or free "
                   "items. Say that Maya will call back today. Two or three "
                   "sentences.")                   # careful rules for complaints
# light rules
CHAT_RULES = ("You are the friendly helper at Maya's Chai Corner. Reply in one "
              "short sentence.")                   # light rules for small talk

def handle(message, user=None):                    # the whole application
    path = route(message)                          # first, pick a path
    if path == "menu":                             # a question: handbook and memory
        reply = answer(message, user)              # retrieval
    elif path == "order":                          # an order: read it, then add up
        items = read_order(message)                # model reads it
        lines = ", ".join(f"{i['qty']} {i['item']}"   # e.g. "2 ginger chai
                          + (" with oat milk" if i["oat_milk"] else "")   # oat milk"
                          for i in items)          # every item
        # code adds up
        reply = f"Got it: {lines}. That comes to {bill(items)} coins."
    elif path == "complaint":                      # a complaint: the larger model
        reply = call(LARGE, [{"role": "system", "content": COMPLAINT_RULES},   # rules
                             {"role": "user", "content": message}])
    else:                                          # small talk: the small model
        reply = call(SMALL, [{"role": "system", "content": CHAT_RULES},   # rules
                             {"role": "user", "content": message}])
    return path, reply                             # which path, and the reply

# four tests
for message in ["Is the granola safe for me?", TESTS[1], TESTS[3], TESTS[4]]:
    LOG.clear()                                    # count this message's calls only
    path, reply = handle(message, user="mia")    # Mia sends it
    print(f"{message}\n[{path}] calls: {len(LOG)}, "    # path and number of calls
          f"tokens: {sum(c['tokens'] for c in LOG)}, "  # tokens for the message
          f"seconds: {sum(c['seconds'] for c in LOG):.1f}")   # and the waiting
    show(reply); print()                           # the reply itself

# a sum to plan
PUZZLE = ("An office wants chai for 23 people. A pot of 6 cups costs 108 coins "
          "and a single cup costs 20 coins. What is the cheapest way to get at "
          "least 23 cups? Give the plan and the total in two sentences.")
for model in [SMALL, LARGE]:                       # the same question to both
    LOG.clear()                                    # count this call only
    reply = call(model, [{"role": "user", "content": PUZZLE}])   # ask
    # cost
    print(f"{model}: {LOG[0]['tokens']} tokens, {LOG[0]['seconds']:.1f} seconds")
    show(reply); print()                           # its answer


# Caching and Cost Control

CACHE = {}                                         # question -> saved answer

def cached_answer(question):                       # look in the cache first
    key = " ".join(question.lower().split())       # lower case, single spaces
    if key in CACHE:                               # asked before?
        return CACHE[key], "cache"                 # then no call at all
    CACHE[key] = answer(question)                  # otherwise ask the model
    return CACHE[key], "model"                     # and save the answer

for question in ["What time do you open?",         # the first time
                 "what time do  you open?",        # same words, different typing
                 "When do you open in the morning?"]:   # same meaning, new words
    start = time.time()                            # time each one
    reply, source = cached_answer(question)        # answer it
    print(f"{source:5s} {time.time() - start:5.2f}s  {question}")   # where from
    show(reply)                                    # and the answer

def similarity(a, b):                              # how close two questions are
    va, vb = embedder.encode([a, b], normalize_embeddings=True)   # their vectors
    return float(va @ vb)                          # cosine similarity, up to 1

PAIRS = [("What time do you open?", "When do you open in the morning?"),   # same
         # same
         ("Is the granola made with peanuts?", "Does your granola have peanuts in it?"),
         # differ
         ("Is the granola made with peanuts?", "Is the muffin made with peanuts?"),
         ("Do you accept cards?", "Do you accept cheques?")]   # different answers
for a, b in PAIRS:                                 # score every pair
    print(f"{similarity(a, b):.2f}  {a}\n      {b}")   # score, then pair

def semantic_answer(question, threshold=0.85):     # reuse answers with close meaning
    for old, saved in CACHE.items():               # every question answered so far
        score = similarity(question, old)          # how close is it?
        if score >= threshold:                     # close enough
            return saved, f"cache {score:.2f}"     # reuse that answer
    reply, _ = cached_answer(question)             # otherwise ask the model
    return reply, "model"                          # and say so

semantic_answer("Is the granola made with peanuts?")  # fill the cache once
for question in ["Does your granola have peanuts in it?",   # same meaning
                 "Is the muffin made with peanuts?"]:     # different meaning!
    reply, source = semantic_answer(question)      # answer it
    print(f"{source:10s} {question}")              # where the answer came from
    show(reply); print()                           # the answer

# a long ask
story = [{"role": "user", "content": "Tell me the story of Maya's Chai Corner: "
          + CHUNKS[0]}]                            # ask for a retelling
response = client.chat.completions.create(         # one call with a limit
    model=SMALL, messages=story, max_tokens=40)    # at most 40 tokens out
print("finish_reason:", response.choices[0].finish_reason)   # why it stopped
print("tokens out:", response.usage.completion_tokens)       # how many it wrote
show(response.choices[0].message.content)          # the cut short reply


# Handling Latency and Streaming

# a long reply
messages = [{"role": "user", "content": "Describe a good masala chai in four "
             "sentences."}]                        # a longer reply to wait for
start = time.time()                                # the clock starts
stream = client.chat.completions.create(           # ask for a stream
    model=SMALL, messages=messages, stream=True)   # pieces arrive as written
pieces, times = [], []                             # the text and arrival times
for chunk in stream:                               # each piece as it arrives
    if chunk.choices and chunk.choices[0].delta.content:   # skip empty pieces
        pieces.append(chunk.choices[0].delta.content)      # keep the new text
        times.append(time.time() - start)          # and when it arrived
for s, piece in list(zip(times, pieces))[:4]:      # the first four pieces
    print(f"{s:5.2f}s  {len(piece):3d} letters arrived")   # when, how much
# how many pieces came in all, and when the last one arrived
print(f" ... {len(pieces)} pieces in all, the last at {times[-1]:.2f}s\n")
show("".join(pieces))                              # the whole reply

from concurrent.futures import ThreadPoolExecutor  # run work at the same time

questions = ["Do you have oat milk?", "Are dogs allowed inside?",   # three questions
             "Is there wifi in the shop?"]         # three separate questions
start = time.time()                                # one after another
one_by_one = [answer(q) for q in questions]        # each waits for the last
print(f"one by one: {time.time() - start:.1f} seconds")   # total wait
start = time.time()                                # all at the same time
with ThreadPoolExecutor() as pool:                 # a small pool of workers
    together = list(pool.map(answer, questions))   # answers come back in order
print(f"together:   {time.time() - start:.1f} seconds\n")   # total wait
for q, a in zip(questions, together):              # show the answers
    print(q); show(a); print()                     # question, answer

from openai import APITimeoutError                 # the error a timeout raises

def with_fallback(messages, seconds):              # large model, if quick enough
    quick = client.with_options(timeout=seconds, max_retries=0)   # a strict client
    try:                                           # try the large model
        # ask
        response = quick.chat.completions.create(model=LARGE, messages=messages)
        return LARGE, response.choices[0].message.content.strip()  # in time
    except APITimeoutError:                        # too slow
        return SMALL, call(SMALL, messages)        # the small model answers instead

# a question
message = [{"role": "user", "content": "In one sentence, why is chai brewed "
            "fresh instead of kept warm?"}]        # any question
for seconds in [1, 30]:                            # a tight and a loose limit
    start = time.time()                            # time the whole thing
    model, reply = with_fallback(message, seconds) # try the large model first
    # who answered
    print(f"limit {seconds}s -> {model}, {time.time() - start:.1f} seconds")
    show(reply); print()                           # the answer


# Practice and Review


# What Comes Next
