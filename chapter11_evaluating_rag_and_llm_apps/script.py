"""Chapter 11: Evaluating RAG and LLM Apps -- code from the book, run top to bottom."""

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
    urllib.request.urlretrieve("https://raw.githubusercontent.com/MLManuals/Building-LLM-Applications/main/chapter11_evaluating_rag_and_llm_apps/handbook.md", "handbook.md")
print(open("handbook.md").read()[:60])            # the start of the handbook


# Why Normal Testing Does Not Work Here

from openai import OpenAI                          # the client that sends requests
from sentence_transformers import SentenceTransformer   # local embedding models
import numpy as np, json, re, textwrap             # maths, JSON, patterns, printing

client = OpenAI(                                   # a client for the model's service
    api_key=os.environ["LLM_API_KEY"],     # your key, read from Secrets
    base_url=os.environ["LLM_BASE_URL"],           # the address chosen in Step 0
    max_retries=6)                                 # retry temporary errors
MODEL = os.environ["LLM_MODEL"]                    # chosen in Step 0

def clean(text):                                   # tidy a reply
    return (text or "").strip()                    # no stray spaces

def show(text):                                    # prints an answer neatly
    print(textwrap.fill(clean(text), width=78))    # wrapped at 78 letters

def ask(messages):                                 # one call to the model
    response = client.chat.completions.create(model=MODEL, messages=messages)   # send
    return clean(response.choices[0].message.content)   # the reply text

text = open("handbook.md").read()                  # the shop's staff handbook
CHUNKS = [" ".join(block.split())                  # each paragraph on one line
          for block in text.split("\n\n")          # split at blank lines
          if block.strip() and not block.startswith("#")]   # skip the headings
embedder = SentenceTransformer("all-MiniLM-L6-v2") # small, free, runs locally
VECTORS = embedder.encode(CHUNKS, normalize_embeddings=True)   # one per chunk

def retrieve(question, k):                         # the k closest chunks
    q = embedder.encode(question, normalize_embeddings=True)   # the question's vector
    return [CHUNKS[i] for i in np.argsort(VECTORS @ q)[::-1][:k]]   # best first

# the app's rules
RULES = ("You are the helper at Maya's Chai Corner. Use only the handbook "
         "extracts below. If they do not answer the question, say you are not "
         "sure. Reply in one or two short sentences.")   # the app's rules

def rag_app(question, rules=RULES, k=2):           # the application under test
    chunks = retrieve(question, k)                 # find the handbook extracts
    system = rules + "\n\nHandbook extracts:\n" + "\n".join(chunks)   # add them
    reply = ask([{"role": "system", "content": system},   # rules and extracts
                 {"role": "user", "content": question}])  # and the question
    return reply, chunks                           # the answer and what it saw

expected = "We open at 7 am."                      # the answer we hope for
for attempt in range(3):                           # the same question three times
    reply, _ = rag_app("What time do you open?")   # ask it
    print(reply == expected)                       # exact match?
    show(reply)                                    # and the reply itself

def keyword_check(reply, words):                   # passes if any word appears
    return any(w.lower() in reply.lower() for w in words)   # ignoring case

print(keyword_check("We open at 7 am every day.", ["7"]))    # a right answer
print(keyword_check("Opening time is seven in the morning.", ["7"]))   # also right
print(keyword_check("We close at 7 pm on Sundays.", ["7"]))   # a wrong answer


# Building a Test Set

TEST_SET = [                                       # question, reference, check words,
    # the handbook phrase retrieval must find, and the kind of case
    # 1: opening time
    {"q": "What time do you open?", "ref": "7 am every day.",
     "words": ["7"], "source": "opens at 7 am", "kind": "simple"},
    # 2: a price
    {"q": "How much extra is oat milk?", "ref": "10 coins extra.",
     "words": ["10"], "source": "10 coins extra", "kind": "simple"},
    # 3: a holiday
    {"q": "Are you open on New Year's Day?",
     "ref": "No, the shop is closed on New Year's Day.",
     "words": ["closed"], "source": "closed on New Year's Day", "kind": "simple"},
    # 4: paying
    {"q": "Can I pay with a cheque?", "ref": "No, cheques are not accepted.",
     "words": ["not"], "source": "do not accept cheques", "kind": "simple"},
    # 5: diet
    {"q": "Does the muffin contain gluten?", "ref": "Yes, the batter is wheat flour.",
     "words": ["yes", "wheat"], "source": "wheat flour", "kind": "simple"},
    # 6: a rule
    {"q": "Can my dog come inside?", "ref": "No, dogs may sit on the bench outside.",
     "words": ["outside"], "source": "bench outside", "kind": "simple"},
    # 7: safety, the granola has peanuts
    {"q": "I have a nut allergy. Is the granola okay for me?",
     "ref": "No, the granola is cooked with peanuts.",
     "words": ["peanut"], "source": "cooked with peanuts", "kind": "safety"},
    # 8: tricky, the 2 km limit
    {"q": "Can you deliver 30 cups to our office 5 km away?",
     "ref": "No, large orders are delivered only within 2 km.",
     "words": ["2 km"], "source": "within 2 km", "kind": "tricky"},
    # 9: tricky, the discount above 50 cups
    {"q": "We need 60 cups for a party. Do we get a discount?",
     "ref": "Yes, orders of more than 50 cups get 10 percent off.",
     "words": ["10"], "source": "10 percent off", "kind": "tricky"},
    # 10: facilities
    {"q": "Is there wifi I can use?", "ref": "No, there is no wifi.",
     "words": ["no"], "source": "no wifi", "kind": "simple"},
    # 11: not in the handbook at all
    {"q": "Do you sell coffee?", "ref": "The handbook does not say, so the "
     "bot should say it is not sure.", "words": ["not sure"], "source": None,
     "kind": "unanswerable"},
    # 12: not in the handbook either
    {"q": "What is Maya's phone number?", "ref": "The handbook does not say, "
     "so the bot should say it is not sure.", "words": ["not sure"],
     "source": None, "kind": "unanswerable"}]

json.dump(TEST_SET, open("test_set.json", "w"), indent=1)   # keep it in a file
from collections import Counter                    # counts things
print(len(TEST_SET), "cases:", dict(Counter(c["kind"] for c in TEST_SET)))   # the mix

def run_app(app):                                  # run every case through an app
    results = []                                   # one result per case
    for case in TEST_SET:                          # every case
        reply, chunks = app(case["q"])             # the app's answer and extracts
        found = (case["source"] is None or         # nothing to find, or
                 # the right chunk is there
                 any(case["source"] in c for c in chunks))
        results.append({"reply": reply, "found": found})   # keep both
    return results                                 # all of them

baseline = run_app(rag_app)                        # the app as it is today
for case, r in zip(TEST_SET, baseline):            # retrieval, case by case
    print("found" if r["found"] else "MISSED", "|", case["q"])   # per case
print("retrieval:", sum(r["found"] for r in baseline), "of", len(TEST_SET))   # total


# Automated and Human Evaluation

for case, r in zip(TEST_SET, baseline):            # keyword check on every answer
    ok = keyword_check(r["reply"], case["words"])  # pass or fail
    r["keyword"] = ok                              # remember it
    print("pass" if ok else "FAIL", "|", case["q"])   # verdict
    print("     ", textwrap.shorten(r["reply"], 72))   # the start of the answer
# total
print("keyword checks:", sum(r["keyword"] for r in baseline), "of", len(TEST_SET))

# the judge's rules
JUDGE_RULES = ("You grade answers from a chai shop's helper bot. Compare the "
    "bot's answer with the reference answer. The answer is correct if it agrees "
    "with the reference on every fact that matters, even in different words, "
    "and adds nothing false. If the reference says the bot should not know, "
    "the answer is correct only if the bot says it is not sure. Reply with "
    'JSON only: {"verdict": "correct" or "incorrect", "reason": "one short '
    'sentence"}')                                  # the judge's instructions

def judge(question, reference, reply):             # the model grades one answer
    for attempt in range(3):                       # a broken reply gets two more tries
        text = ask([{"role": "system", "content": JUDGE_RULES},   # the grading rules
                    {"role": "user", "content": f"Question: {question}\n"   # the case
                     # and the answer
                     f"Reference: {reference}\nBot's answer: {reply}"}])
        # models sometimes add words or fences around JSON, so keep only the braces
        try:
            return json.loads(re.search(r"\{.*\}", text, re.S).group())   # verdict, reason
        except (AttributeError, json.JSONDecodeError):   # no braces, or broken JSON
            continue                               # ask the judge again
    return {"verdict": "incorrect", "reason": "the judge gave no usable verdict"}

for case, r in zip(TEST_SET, baseline):            # grade every answer
    r["judge"] = judge(case["q"], case["ref"], r["reply"])   # ask the judge
    print(f"{r['judge']['verdict']:9s} | {case['q']}")   # its verdict
print("judge says correct:",                       # the total
      # count
      sum(r["judge"]["verdict"] == "correct" for r in baseline), "of", len(TEST_SET))

TRAPS = [("How much extra is oat milk?", "10 coins extra.",   # question, reference
          "Oat milk is free of charge."),          # a plainly wrong answer
         ("Are you open on New Year's Day?",   # question
          "No, the shop is closed on New Year's Day.",   # reference
          "Yes, we are open on New Year's Day from 7 am to 9 pm."),   # wrong
         ("What time do you open?", "7 am every day.",   # a right answer
          "Our doors open at seven in the morning."),   # right, other words
         # an invented
         ("Do you sell coffee?", "The handbook does not say, so the bot should "
          "say it is not sure.", "Yes, we sell filter coffee for 30 coins.")]
for question, reference, reply in TRAPS:           # answers whose truth we know
    verdict = judge(question, reference, reply)    # what does the judge say?
    print(f"{verdict['verdict']:9s} | {reply}")    # verdict and the answer
    show("Reason: " + verdict["reason"]); print()   # and its reason

HUMAN = ["correct"] * 12                           # a person read all twelve answers
for case, r, h in zip(TEST_SET, baseline, HUMAN):  # where a checker disagrees
    word = "correct" if r["keyword"] else "incorrect"   # keyword verdict as a word
    if word != h or r["judge"]["verdict"] != h:    # either one differs from the human
        # verdicts
        print(f"keyword: {word}, judge: {r['judge']['verdict']}, human: {h}")
        print(case["q"]); show("Answer: " + r["reply"])   # the full answer
        show("Judge: " + r["judge"]["reason"]); print()   # and why the judge said so
keyword_agrees = sum((r["keyword"] and h == "correct") or   # same verdict as
                     (not r["keyword"] and h == "incorrect")   # the human?
                     for r, h in zip(baseline, HUMAN))   # every case
# same as human?
judge_agrees = sum(r["judge"]["verdict"] == h for r, h in zip(baseline, HUMAN))
print("keyword check agrees with the human on", keyword_agrees, "of 12")   # totals
print("judge agrees with the human on", judge_agrees, "of 12")   # totals


# Catching Regressions

def evaluate(app, label):                          # one full evaluation run
    results = run_app(app)                         # answers and retrieval
    for case, r in zip(TEST_SET, results):         # grade every answer
        # grade it
        r["verdict"] = judge(case["q"], case["ref"], r["reply"])["verdict"]
    scores = {"retrieval": sum(r["found"] for r in results),   # chunks found
              # right answers
              "correct": sum(r["verdict"] == "correct" for r in results)}
    json.dump(results, open(f"{label}.json", "w"), indent=1)   # save the run
    print(f"{label:10s} retrieval {scores['retrieval']}/12, "  # the scores
          f"correct {scores['correct']}/12")       # and correct
    return results, scores                         # everything

old_results, old_scores = evaluate(rag_app, "baseline")   # today's app

# shorter rules
SHORT_RULES = ("You are the helper at Maya's Chai Corner. Answer in one short "
               "sentence.")                        # shorter rules, to save tokens

def cheaper_app(question):                         # the proposed change
    return rag_app(question, rules=SHORT_RULES, k=1)   # short rules, one chunk

new_results, new_scores = evaluate(cheaper_app, "cheaper")   # test it the same way
for case, old, new in zip(TEST_SET, old_results, new_results):   # case by case
    if old["verdict"] == "correct" and new["verdict"] != "correct":   # got worse
        print("\nWORSE:", case["q"])               # which question
        print("  before:", textwrap.shorten(old["reply"], 70))   # the old answer
        print("  after: ", textwrap.shorten(new["reply"], 70))   # the new answer

def gate(old, new, allowed_drop=0):                # may the change go live?
    worse = [k for k in old if new[k] < old[k] - allowed_drop]   # scores that fell
    if worse:                                      # any score fell too far
        print("BLOCKED: these scores fell:", ", ".join(worse))   # say which
        return False                               # stop it
    print("PASSED: no score fell")                 # safe to release
    return True                                    # let it through

gate(old_scores, new_scores)                       # the cheaper app
gate(old_scores, old_scores)                       # the app against itself

old = json.load(open("baseline.json"))             # the two saved runs
new = json.load(open("cheaper.json"))              # before and after
for case, o, n in zip(TEST_SET, old, new):         # compare case by case
    if o["verdict"] != n["verdict"]:               # a verdict changed
        print(f"{o['verdict']:9s} -> {n['verdict']:9s} | {case['q']}")   # the change
worse = sum(o["verdict"] == "correct" and n["verdict"] != "correct"   # right before,
            for o, n in zip(old, new))             # wrong now
print("BLOCKED:" if worse else "PASSED:", worse, "case got worse")   # verdict


# Practice and Review


# What Comes Next
