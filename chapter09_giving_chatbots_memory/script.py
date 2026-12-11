"""Chapter 9: Giving Chatbots Memory -- code from the book, run top to bottom."""

# Step 0: choose the model this notebook talks to
import os, subprocess, time, getpass                # settings, programs, waiting, hidden input

PROVIDERS = {                                       # address, small model, larger model, secret
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/",
               "gemma-4-31b-it", "gemini-3.5-flash", "GEMINI_API_KEY"),
    "openai": ("https://api.openai.com/v1/",
               "gpt-4.1-nano", "gpt-4.1-mini", "OPENAI_API_KEY"),
    "anthropic": ("https://api.anthropic.com/v1/",
                  "claude-haiku-5-5", "claude-sonnet-5-5", "ANTHROPIC_API_KEY")}

def read_key(secret):                               # Colab Secrets first, else typed in
    try:
        from google.colab import userdata           # only exists inside Colab
        return userdata.get(secret)                 # the key saved in Secrets
    except Exception:
        return getpass.getpass(f"Paste your {secret} (it stays hidden): ")

has_key = input("Do you have an API key for Gemini, OpenAI or Anthropic? (y/n) ")
if has_key.strip().lower().startswith("y"):         # yes: use that company's models
    provider = input("Which one? (gemini / openai / anthropic) ").strip().lower()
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


# Short Term vs Long Term Memory

from openai import OpenAI                          # the client that sends requests
import json, re, textwrap                          # JSON, patterns, neat printing

client = OpenAI(                                   # a client for the model's service
    api_key=os.environ["LLM_API_KEY"],        # your key, read from Secrets
    base_url=os.environ["LLM_BASE_URL"],           # the address chosen in Step 0
    max_retries=6)                                 # retry temporary errors
# the free open model from Chapter 8
MODEL = os.environ["LLM_MODEL"]                    # chosen in Step 0

def clean(text):                                   # drop the model's thinking notes
    # remove <thought>...</thought>
    return re.sub(r"<thought>.*</thought>", "", text or "", flags=re.S).strip()

def show(text):                                    # prints an answer neatly
    for line in clean(text).split("\n"):           # keep the model's line breaks
        print(textwrap.fill(line, width=78))       # wrap each line at 78 letters

def ask(messages):                                 # one call: the reply and its size
    # send the messages
    response = client.chat.completions.create(model=MODEL, messages=messages)
    text = clean(response.choices[0].message.content)   # the answer itself
    return text, response.usage.prompt_tokens      # and how many tokens it read

# the standing rules
RULES = ("You are the friendly helper at Asha's Chai Corner. Answer in one or two "
         "short sentences.")                       # the standing rules

first = [{"role": "system", "content": RULES},     # a first conversation
         # she says it
         {"role": "user", "content": "Hi, I'm Meera. My usual is a ginger chai."}]
show(ask(first)[0])                                # the bot's reply
later = [{"role": "system", "content": RULES},     # a new conversation, next day
         {"role": "user", "content": "Hi! Can I have my usual, please?"}]   # she asks
show(ask(later)[0])                                # does it remember?

TURNS = [                                          # one morning's conversation
    "Hi, I'm Meera. I work at the Infosys office on Station Road.",   # who she is
    "My usual is a ginger chai, made with oat milk.",   # her usual
    "Important: I'm allergic to peanuts, so no poha for me.",   # an allergy
    "Our team usually wants the delivery at 4 pm.",   # a time
    "How was your weekend?",                       # then small talk
    "The weather has been so hot lately.",         # more small talk
    "Do you ever close early in summer?",          # a question
    "My colleague Arjun says your samosas are the best.",   # a compliment
    "Is it busy in the mornings?",                 # another question
    "I love the smell of cardamom.",               # more chat
    "Do you play music in the shop?",              # and more
    "Okay, I'd better get back to work."]          # goodbye
messages = [{"role": "system", "content": RULES}]  # the history starts with the rules
sizes = []                                         # tokens read at every turn
for turn in TURNS:                                 # Meera says each thing in turn
    messages.append({"role": "user", "content": turn})   # add her message
    answer, tokens = ask(messages)                 # the model reads the whole history
    messages.append({"role": "assistant", "content": answer})   # and its reply
    sizes.append(tokens)                           # how big the history has become
print("tokens read at each turn:", sizes)          # the growth

PROBES = [("What's my name?", ["meera"]),          # questions about early facts
          ("Can I have my usual, please?", ["ginger"]),   # and the words
          ("Can I have the poha today?", ["peanut", "allerg"]),   # a right answer
          ("What time do we want the delivery?", ["4"])]   # should use

def test_memory(history, label):                   # ask every probe with this history
    right = 0                                      # probes answered correctly
    for question, words in PROBES:                 # one probe at a time
        # ask it
        answer, tokens = ask(history + [{"role": "user", "content": question}])
        ok = any(w in answer.lower() for w in words)   # does it use the fact?
        right += ok                                # count a right answer
        # the result
        print(f"  {'ok ' if ok else 'NO '} {question:36s} {tokens:4d} tokens")
    print(f"{label}: {right} of {len(PROBES)} remembered")   # the score

test_memory(messages, "full history")              # every message kept


# Summarizing Long Conversations

# the rules plus the last n messages
def keep_last(history, n):
    return [history[0]] + history[-n:]             # history[0] is the rules

test_memory(keep_last(messages, 6), "last 6 messages")   # only the end of the chat

# what a good summary keeps
SUMMARY_RULES = ("Summarize this conversation between a customer and a chai shop "
                 "in at most five short lines. Keep every fact about the customer: "
                 "name, workplace, orders, preferences, allergies and times. "
                 "Leave out small talk.")          # what a good summary keeps

def summarize(history):                            # many messages -> a few lines
    # the chat as text
    chat = "\n".join(f"{m['role']}: {m['content']}" for m in history[1:])
    # ask for a summary
    summary, _ = ask([{"role": "system", "content": SUMMARY_RULES},
                      {"role": "user", "content": chat}])   # of that text
    return summary                                 # a few lines

# older part, and the last 6 messages
old, recent = messages[:-6], messages[-6:]
summary = summarize(old)                           # squeeze the older part
show(summary)                                      # see what it kept

compact = ([{"role": "system", "content": RULES +  # the rules, plus the summary
             # then the recent messages
             "\nSummary of the conversation so far:\n" + summary}] + recent)
test_memory(compact, "summary + last 6")           # the same four probes


# Storing and Retrieving User Facts

import sqlite3                                     # a small database in one file

store = sqlite3.connect("memory.db")               # long term memory lives here
store.execute("""CREATE TABLE IF NOT EXISTS facts (   # make the table once
                   user TEXT, key TEXT, value TEXT,   -- whose fact, which, what
                   PRIMARY KEY (user, key))""")    # one value per user and key
store.commit()                                     # save it

def remember(user, key, value):                    # save or replace one fact
    # add or replace
    store.execute("INSERT OR REPLACE INTO facts VALUES (?, ?, ?)", (user, key, value))
    store.commit()                                 # save it

def recall(user):                                  # every fact about one user
    # this user's rows
    rows = store.execute("SELECT key, value FROM facts WHERE user = ?", (user,))
    return {key: value for key, value in rows}     # as a dictionary

def forget(user):                                  # delete everything about a user
    # remove all their rows
    store.execute("DELETE FROM facts WHERE user = ?", (user,))
    store.commit()                                 # save it

EXTRACT_RULES = (                                  # what to keep, and the format
    "Read the conversation and list facts about the customer that would help "
    "serve them next time, such as their name, workplace, usual order, allergies "
    "and delivery times. Only include things they said seriously about "
    "themselves. Reply with JSON only, as a list of objects with a short "
    "snake_case key and a value, for example "
    '[{"key": "usual_order", "value": "masala chai"}].')

def extract_facts(history):                        # conversation -> list of facts
    # the chat as text
    chat = "\n".join(f"{m['role']}: {m['content']}" for m in history[1:])
    text, _ = ask([{"role": "system", "content": EXTRACT_RULES},   # ask for the facts
                   {"role": "user", "content": chat}])   # in that chat
    text = text.strip().removeprefix("```json").removesuffix("```")   # drop fences
    return json.loads(text)                        # the JSON text as Python

facts = extract_facts(messages)                    # read Meera's morning chat
for f in facts:                                    # save each fact
    remember("meera", f["key"], f["value"])        # into the database
print(json.dumps(recall("meera"), indent=1))       # what is stored now

def start_chat(user):                              # a new conversation, with memory
    facts = recall(user)                           # what we know about this user
    notes = "\n".join(f"- {k}: {v}" for k, v in facts.items())   # one line each
    return [{"role": "system", "content": RULES +  # the rules, plus the facts
             # added to the rules
             "\nWhat you remember about this customer:\n" + notes}]

for question in ["Hi! Can I have my usual, please?",   # three new conversations,
                 "Can I get a poha with that?",        # each starting fresh
                 "When will the team's order arrive?"]:   # no history at all
    # memory, then the question
    history = start_chat("meera") + [{"role": "user", "content": question}]
    answer, tokens = ask(history)                  # one reply
    print(f"Q: {question}  ({tokens} tokens)")     # the question
    show("A: " + answer); print()                  # the answer

update = [{"role": "system", "content": RULES},    # a chat a week later
          # a change
          {"role": "user", "content": "Hi, Meera here. I've switched from ginger "
                                      "chai to cardamom chai, still with oat milk."}]
for f in extract_facts(update):                    # read the new facts
    remember("meera", f["key"], f["value"])        # same key replaces the old value
print(json.dumps(recall("meera"), indent=1))       # what is stored now


# When Memory Helps and When It Hurts

joke = [{"role": "system", "content": RULES},      # a customer having fun
        # a joke and a fact
        {"role": "user", "content": "I'm Arjun, the king of samosas, ha ha. Seriously "
                                    "though, I can't have gluten, so no samosas."}]
print(extract_facts(joke))                         # what would be saved?

for question in ["Are you open on Sundays?",       # questions that need no memory
                 "What's the weather usually like in July?"]:   # and the weather
    # with memory
    answer, _ = ask(start_chat("meera") + [{"role": "user", "content": question}])
    print("Q:", question); show("A: " + answer); print()   # question and answer

print(len(recall("meera")), "facts before")        # what is stored about Meera
forget("meera")                                    # she asks to be forgotten
print(len(recall("meera")), "facts after")         # nothing left
# a new chat
answer, _ = ask(start_chat("meera") + [{"role": "user", "content": "My usual, please!"}])
show(answer)                                       # does it still know her?


# Practice and Review


# What Comes Next
