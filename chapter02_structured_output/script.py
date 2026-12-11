"""Chapter 2: Structured Output -- code from the book, run top to bottom."""

# Step 0: choose the model this notebook talks to
import os, subprocess, time, getpass                # settings, programs, waiting, hidden input

PROVIDERS = {                                       # address, small model, larger model, secret
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/",
               "gemini-3.5-flash-lite", "gemini-3.5-flash", "GEMINI_API_KEY"),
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


# Why Free Text Breaks Applications

from openai import OpenAI           # the client that sends our requests
import textwrap                     # for wrapping long answers

# a client for Gemini; max_retries lets the library wait and retry
# temporary errors for us, as Chapter 1 explained
client = OpenAI(
    api_key=os.environ["LLM_API_KEY"],   # your key, read from Secrets
    # the address of Gemini's service, which speaks the OpenAI format
    base_url=os.environ["LLM_BASE_URL"],           # the address chosen in Step 0
    max_retries=6,                  # retry temporary errors up to 6 times
)                                   # the client is ready
MODEL = os.environ["LLM_MODEL"]                    # chosen in Step 0

def show(text):                     # prints an answer neatly
    # wrap each paragraph of an answer at 76 characters and print it
    for paragraph in text.strip().split("\n"):
        print(textwrap.fill(paragraph, width=76))   # one wrapped paragraph

# the shop's menu as a Python dictionary: item name -> price in rupees
MENU = {"masala chai": 30, "ginger chai": 30, "cardamom chai": 35,
        "samosa": 20, "bun maska": 25, "parle g biscuits": 10}

# the chatbot's rules from Chapter 1, with the menu written into them
RULES = ("You are the friendly helper at Asha's Chai Corner. Menu: "
         # turn every menu pair into text like "masala chai 30 rupees"
         + ", ".join(f"{name} {price} rupees" for name, price in MENU.items())
         + ". Answer in at most two short sentences.")   # the last rule
show(RULES)                                      # print the finished rules

# three orders, the way real customers might type them
orders = ["Two masala chai and one samosa, please.",
          "One ginger chai, two bun maska and a pack of Parle G.",
          "Three cardamom chai and one samosa. How much?"]
replies = []                                     # we keep every reply
for order in orders:                             # one order at a time
    response = client.chat.completions.create(   # send it to the model
        model=MODEL,                             # which model answers
        messages=[{"role": "system", "content": RULES},   # the rules
                  {"role": "user", "content": order}])    # the order
    reply = response.choices[0].message.content  # the reply text
    replies.append(reply)                        # save it for later
    show("Bot: " + reply)                        # print the reply
    print()                                      # a blank line between

import re                                        # Python's pattern matcher

for reply in replies:                            # each of the three replies
    # look for a number followed by the word "rupees"
    found = re.search(r"(\d+) rupees", reply)
    # print the number if a match was found, otherwise None
    print(found.group(1) if found else None)


# JSON Mode and Schemas

import json                                   # Python's JSON tools

# an order written as a Python dictionary
order = {"items": [{"name": "masala chai", "quantity": 2},
                   {"name": "samosa", "quantity": 1}],
         "total": 80}
text = json.dumps(order)                      # dictionary -> JSON text
show(text)                                    # print the JSON text
back = json.loads(text)                       # JSON text -> dictionary
print(back["items"][0]["name"], back["total"])   # read single values

# ask for JSON in words only, describing the shape we want
ASK_JSON = ("Turn the customer's order into JSON with a list called items "
            "(each with name and quantity) and the total in rupees. Menu: "
            # the menu again, as "name price rupees" pairs
            + ", ".join(f"{n} {p} rupees" for n, p in MENU.items()) + ".")
response = client.chat.completions.create(    # send the request
    model=MODEL,                              # which model answers
    messages=[{"role": "system", "content": ASK_JSON},     # the job
              {"role": "user", "content": orders[0]}])     # the first order
text = response.choices[0].message.content    # the reply text
print(text)                                   # what the model wrote

try:                                          # try something that may fail
    json.loads(text)                          # try to read it as JSON
    print("parsed fine")                      # we only get here if it worked
except json.JSONDecodeError as e:             # it is not valid JSON
    print("JSONDecodeError:", e)              # print the error message

for order_text in orders:                     # the same three orders
    response = client.chat.completions.create(   # send each one
        model=MODEL,                          # which model answers
        # ask for JSON, without saying what shape it should have
        messages=[{"role": "user", "content": "Turn this order into JSON: "
                   + order_text}],
        response_format={"type": "json_object"})   # JSON mode: valid JSON only
    data = json.loads(response.choices[0].message.content)  # always parses
    show(json.dumps(data))                    # print it, wrapped
    print()                                   # a blank line between

for order_text in orders:                    # the same three orders
    response = client.chat.completions.create(   # send each one
        model=MODEL,                         # which model answers
        messages=[{"role": "system", "content": ASK_JSON},   # shape described
                  {"role": "user", "content": order_text}],  # the order
        response_format={"type": "json_object"})             # JSON mode
    data = json.loads(response.choices[0].message.content)  # read the JSON
    show(json.dumps(data))                   # print it, wrapped
    print()                                  # a blank line between

from pydantic import BaseModel             # describes the shape of data

class Item(BaseModel):                     # one line of the order
    name: str                              # the item's name, as text
    quantity: int                          # how many, as a whole number

class Order(BaseModel):                    # the whole order
    items: list[Item]                      # a list of Item lines
    total: int                             # the total in rupees

response = client.chat.completions.parse(  # parse, not create
    model=MODEL,                           # which model answers
    messages=[{"role": "system", "content": ASK_JSON},    # the job
              {"role": "user", "content": orders[1]}],    # the second order
    response_format=Order)                 # the shape the answer must have
order = response.choices[0].message.parsed # already a Python Order object
show(str(order))                           # the whole object, wrapped
# reach single values directly, with no searching at all
print(order.items[0].name, order.items[0].quantity, order.total)

# the part of the schema that describes one Item
show(json.dumps(Order.model_json_schema()["$defs"]["Item"]["properties"]))


# Validating and Repairing Output

from typing import Literal                 # "one of these exact values"
from pydantic import Field                 # extra rules for a single field

# the six exact names a menu item may have
MenuName = Literal["masala chai", "ginger chai", "cardamom chai",
                   "samosa", "bun maska", "parle g biscuits"]

class Line(BaseModel):                     # one line of the order
    name: MenuName                         # must be an exact menu name
    quantity: int = Field(ge=1, le=20)     # a whole number from 1 to 20

class CleanOrder(BaseModel):               # the whole order, with no total
    items: list[Line]                      # the lines the shop can make
    not_on_menu: list[str]                 # anything the shop does not sell

# the model's whole job, in a few words
READER = ("Read the customer's order. Put every item the shop sells in items, "
          "using the exact menu name. Put anything else they ask for in "
          "not_on_menu.")

def read_order(text):                      # text in, CleanOrder out
    response = client.chat.completions.parse(   # ask with the schema
        model=MODEL,                       # which model answers
        messages=[{"role": "system", "content": READER},   # the job
                  {"role": "user", "content": text}],      # the order
        response_format=CleanOrder)                        # the shape
    return response.choices[0].message.parsed            # a CleanOrder

def total(order):                          # the bill, worked out in Python
    # price from the menu times quantity, added up, done by Python
    return sum(MENU[line.name] * line.quantity for line in order.items)

for text in orders:                        # the same three orders
    o = read_order(text)                   # the model reads the order
    # print the lines it found and the total that Python worked out
    print([(line.name, line.quantity) for line in o.items], "->", total(o))

# an order with something the shop does not sell
o = read_order("One masala chai, one filter coffee and two samosas.")
print([(line.name, line.quantity) for line in o.items])   # what we can make
print("not on menu:", o.not_on_menu)                      # what we cannot
print("total:", total(o))                                 # the bill

def strip_fences(text):                       # removes ``` lines
    text = text.strip()                       # drop spaces at both ends
    if text.startswith("```"):                # a fenced block?
        text = text.split("\n", 1)[1]         # drop the first line, ```json
        text = text.rsplit("```", 1)[0]       # drop the closing ```
    return text                               # the JSON on its own

from pydantic import ValidationError         # raised when a check fails

def parse_with_repair(messages, tries=3):     # ask, check, and fix if needed
    for attempt in range(1, tries + 1):       # attempt 1, 2 and 3
        # ask the model and take the text of its reply
        reply = client.chat.completions.create(model=MODEL, messages=messages)
        text = reply.choices[0].message.content
        try:                                  # try to read and check it
            # read the text as JSON and check it against CleanOrder
            return CleanOrder.model_validate_json(strip_fences(text))
        except ValidationError as e:          # a rule was broken
            problem = str(e).split("\n")[0:3]     # the first lines of the error
            # report the failure, wrapped so it fits on the page
            show(f"attempt {attempt} failed: " + " | ".join(problem))
            # show the model its own answer and the error, and ask for a fix
            messages = messages + [
                {"role": "assistant", "content": text},
                {"role": "user", "content": "That JSON is not valid: "
                 + str(e) + "\nReturn only the corrected JSON."}]
    # three failures: stop, rather than pretend the answer is fine
    raise ValueError("no valid order after several tries")

# the shape described in words only, with the menu names spelled out
PLAIN = ("Turn the order into JSON with two keys: items (a list of objects "
         "with name and quantity) and not_on_menu (a list of strings). "
         "Menu names: masala chai, ginger chai, cardamom chai, samosa, "
         "bun maska, parle g biscuits.")

# the three earlier orders, plus the one with the filter coffee
for text in orders + ["One masala chai, one filter coffee and two samosas."]:
    print("ORDER:", text)                      # which order this is
    # ask, check and repair if needed
    o = parse_with_repair([{"role": "system", "content": PLAIN},
                           {"role": "user", "content": text}])
    # print the lines it found and anything not on the menu
    print("  ->", [(l.name, l.quantity) for l in o.items], o.not_on_menu)

# three orders that real customers might send
for text in ["Two cutting chai and one samosa.",
             "Twenty five masala chai for our office party.",
             "One chai and one samosa, please."]:
    print("ORDER:", text)                      # which order this is
    # ask, check and repair if needed
    o = parse_with_repair([{"role": "system", "content": PLAIN},
                           {"role": "user", "content": text}])
    # print the lines it found and anything not on the menu
    print("  ->", [(l.name, l.quantity) for l in o.items], o.not_on_menu)

# the six exact names a menu item may have
MenuName = Literal["masala chai", "ginger chai", "cardamom chai",
                   "samosa", "bun maska", "parle g biscuits"]

class Line(BaseModel):                     # one line of the order
    name: MenuName                         # an exact menu name
    quantity: int = Field(ge=1)            # at least one, with no upper limit

class SafeOrder(BaseModel):                # the order, with a way to ask
    items: list[Line]                      # what the shop can make
    not_on_menu: list[str]                 # what it cannot
    question: str | None                   # a question for the customer,
                                           # or None if nothing is unclear

# the job, now with a clear instruction never to guess
CAREFUL = ("Read the customer's order using only exact menu names. Never "
           "guess: if the customer names something that could mean more than "
           "one menu item, or something you do not recognise, leave it out "
           "of items and write a short question to ask them.")

def read_safely(text):                     # text in, SafeOrder out
    response = client.chat.completions.parse(   # ask with the schema
        model=MODEL,                       # which model answers
        messages=[{"role": "system", "content": CAREFUL},   # the job
                  {"role": "user", "content": text}],       # the order
        response_format=SafeOrder)                          # the shape
    return response.choices[0].message.parsed             # a SafeOrder

# the same three hard orders
tricky = ["Two cutting chai and one samosa.",
          "Twenty five masala chai for our office party.",
          "One chai and one samosa, please."]
results = [read_safely(text) for text in tricky]   # read all three orders
for text, o in zip(tricky, results):               # each order with its result
    print("ORDER:", text)                          # which order this is
    print("  items:", [(l.name, l.quantity) for l in o.items])   # what it read
    show("  question: " + str(o.question))   # wrapped, it can be long

def problems(order):                          # the shop's own rules
    found = []                                # nothing wrong yet
    for line in order.items:                  # check every line
        if line.quantity > 20:                # the shop's own rule
            # a large order needs a person to say yes
            found.append(f"{line.quantity} {line.name}: large order, "
                         "ask Asha to confirm")
    if order.not_on_menu:                     # things the shop cannot make
        found.append("not on the menu: " + ", ".join(order.not_on_menu))
    if order.question:                        # the model was unsure
        found.append("ask the customer first")    # so do not guess
    return found                              # every problem we found

for text, o in zip(tricky, results):          # each order with its result
    print(text)                               # the order
    # the problems, or "ready for the till" when there are none
    print("  ->", problems(o) or "ready for the till")


# Getting the Model to Follow a Format Reliably

# twenty orders, each paired with the answer we expect from the reader:
# (what the customer typed, {menu name: quantity})
TEST = [
 ("Two masala chai and one samosa.", {"masala chai": 2, "samosa": 1}),
 ("One ginger chai, two bun maska and a pack of Parle G.",
  {"ginger chai": 1, "bun maska": 2, "parle g biscuits": 1}),
 ("Three cardamom chai and one samosa.", {"cardamom chai": 3, "samosa": 1}),
 ("Four samosas please.", {"samosa": 4}),
 ("A masala chai and a ginger chai.", {"masala chai": 1, "ginger chai": 1}),
 ("Five bun maska for the office.", {"bun maska": 5}),
 ("Two cardamom chai, two samosas and two bun maska.",
  {"cardamom chai": 2, "samosa": 2, "bun maska": 2}),
 ("One Parle G and one masala chai.", {"parle g biscuits": 1, "masala chai": 1}),
 ("Six masala chai, no sugar in two of them.", {"masala chai": 6}),
 ("I would like three ginger chai and three samosas.",
  {"ginger chai": 3, "samosa": 3}),
 ("One of each chai, please.",
  {"masala chai": 1, "ginger chai": 1, "cardamom chai": 1}),
 ("Two packs of Parle G biscuits.", {"parle g biscuits": 2}),
 ("A samosa and a cup of cardamom chai.", {"samosa": 1, "cardamom chai": 1}),
 ("Ten masala chai for a meeting.", {"masala chai": 10}),
 ("Two bun maska and two ginger chai, to take away.",
  {"bun maska": 2, "ginger chai": 2}),
 ("One samosa, one bun maska, one masala chai.",
  {"samosa": 1, "bun maska": 1, "masala chai": 1}),
 ("Four cardamom chai and two packs of Parle G.",
  {"cardamom chai": 4, "parle g biscuits": 2}),
 ("Just one ginger chai.", {"ginger chai": 1}),
 ("Three samosas and a masala chai.", {"samosa": 3, "masala chai": 1}),
 ("Two masala chai, three samosas, one bun maska and one Parle G.",
  {"masala chai": 2, "samosa": 3, "bun maska": 1, "parle g biscuits": 1}),
]
print(len(TEST), "test orders")               # check how many we wrote

def grade(text, expected):                     # turns a reply into an outcome
    # turn the model's text into one of four outcomes
    try:
        data = json.loads(text)                  # is it JSON at all?
    except json.JSONDecodeError:                 # no:
        return "not JSON"
    try:
        order = CleanOrder.model_validate(data)  # does it have our shape?
    except ValidationError:                      # no:
        return "wrong shape"
    got = {l.name: l.quantity for l in order.items}   # what it read
    return "correct" if got == expected else "wrong items"   # right or wrong

from collections import Counter               # counts the outcomes
outcomes = {"plain": [], "JSON mode": [], "schema": []}   # one list per way
for text, expected in TEST:                   # every test order
    msgs = [{"role": "system", "content": PLAIN},    # the same instructions
            {"role": "user", "content": text}]       # and the order
    # 1. ask in words only
    r = client.chat.completions.create(model=MODEL, messages=msgs)
    outcomes["plain"].append(grade(r.choices[0].message.content, expected))
    # 2. JSON mode
    r = client.chat.completions.create(model=MODEL, messages=msgs,
                                       response_format={"type": "json_object"})
    outcomes["JSON mode"].append(grade(r.choices[0].message.content, expected))
    # 3. a schema
    r = client.chat.completions.parse(model=MODEL, messages=msgs,
                                      response_format=CleanOrder)
    outcomes["schema"].append(grade(r.choices[0].message.content, expected))
for way, results in outcomes.items():         # print a summary for each way
    print(f"{way:10s}", dict(Counter(results)))

# the snack question from Chapter 1
question = [{"role": "user",
             "content": "Name one snack that goes well with chai. Two words at most."}]
for temp in [1.0, 0.0]:                        # a normal setting, then zero
    answers = []                               # the answers at this setting
    for i in range(3):                         # ask three times at this setting
        r = client.chat.completions.create(model=MODEL, messages=question,
                                           temperature=temp)   # the setting
        answers.append(r.choices[0].message.content.strip())  # keep the answer
    print(f"temperature {temp}:", answers)     # all three answers together


# Practice and Review


# What Comes Next
