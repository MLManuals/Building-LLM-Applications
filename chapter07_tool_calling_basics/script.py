"""Chapter 7: Tool Calling Basics -- code from the book, run top to bottom."""

# Step 0: choose the model this notebook talks to
import os, subprocess, time, getpass                # settings, programs, waiting, hidden input

PROVIDERS = {                                       # address, small model, larger model, secret
    "anthropic": ("https://api.anthropic.com/v1/",
                  "claude-haiku-5-5", "claude-sonnet-5-5", "ANTHROPIC_API_KEY"),
    "openai": ("https://api.openai.com/v1/",
               "gpt-4.1-nano", "gpt-4.1-mini", "OPENAI_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/",
               "gemini-3.5-flash-lite", "gemini-3.5-flash", "GEMINI_API_KEY")}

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


# Why Models Need Tools

from openai import OpenAI                          # the client that sends requests
import textwrap                                    # for wrapping long answers

client = OpenAI(                                   # a client for the model's service
    api_key=os.environ["LLM_API_KEY"],     # your key, read from Secrets
    base_url=os.environ["LLM_BASE_URL"],           # the address chosen in Step 0
    max_retries=6)                                 # retry temporary errors
MODEL = os.environ["LLM_MODEL"]                    # chosen in Step 0

def show(text):                                    # prints an answer neatly
    for line in text.strip().split("\n"):         # keep the model's line breaks
        print(textwrap.fill(line, width=78))       # wrap each line at 78 letters

def ask_model(messages):                           # one call, no tools
    # send the messages
    response = client.chat.completions.create(model=MODEL, messages=messages)
    return response.choices[0].message.content     # the text of the reply

import re                                          # for finding numbers in text
from collections import Counter                    # counts how often each answer comes

# a real office order, as one long string
ORDER = ("An office ordered 37 masala chai at 20 coins, 19 ginger chai at 25 "
         "coins, 23 muffins at 15 coins, 14 granola at 40 coins and 9 toast "
         "at 30 coins. 11 of the chais were made with oat milk, which costs 10 "
         "coins extra each. Orders of more than 50 cups get 10 percent off the "
         "whole bill. What is the final bill?")    # a real office order
answers = Counter()                                # answer -> how many times
for _ in range(8):                                 # ask the same question 8 times
    reply = ask_model([{"role": "user", "content": # ask without tools
                        # just the number
                        ORDER + " Reply with just the number of coins."}])
    numbers = re.findall(r"\d[\d,.]*", reply)      # every number in the reply
    answers[numbers[-1].replace(",", "")] += 1     # the last one is the answer
print(answers)                                     # each answer and its count

for question in ["What is the weather in London right now?",   # live information
                 "What is the date today?"]:                 # and today's date
    print("Q:", question)                          # the question
    show("A: " + ask_model([{"role": "user", "content": question}]))   # reply


# Defining a Tool the Model Can Call

MENU = {"masala chai": 20, "ginger chai": 25, "cardamom chai": 25,   # item -> price
        "muffin": 15, "toast": 30, "granola": 40} # prices from the handbook
OAT_MILK = 10                                      # extra coins per oat milk chai
CHAIS = {"masala chai", "ginger chai", "cardamom chai"}   # items counted as cups

def bill_total(items, oat_milk_cups=0):            # the exact bill, in Python
    subtotal, cups = 0, 0                          # running total, cups of chai
    for line in items:                             # each {"item": .., "quantity": ..}
        name = line["item"].lower().rstrip("s")    # "Muffins" -> "muffin"
        if name not in MENU:                       # not something the shop sells
            return {"error": f"{line['item']} is not on the menu"}   # say so
        subtotal += MENU[name] * line["quantity"]  # price times quantity
        cups += line["quantity"] if name in CHAIS else 0   # count the chai cups
    subtotal += OAT_MILK * oat_milk_cups           # the oat milk extras
    discount = subtotal // 10 if cups > 50 else 0  # 10 percent off over 50 cups
    return {"subtotal": subtotal, "cups": cups, "discount": discount,   # every number
            "total": subtotal - discount}          # every number the model needs

print(bill_total([{"item": "masala chai", "quantity": 37},   # the office order
                  {"item": "ginger chai", "quantity": 19},   # each item
                  {"item": "muffins", "quantity": 23},   # and how many
                  {"item": "granola", "quantity": 14},   # of it
                  # with oat milk
                  {"item": "toast", "quantity": 9}], oat_milk_cups=11))

BILL_TOOL = {                                      # how the model learns about it
    "type": "function",                            # a tool that is a function
    "function": {                                  # its details
        "name": "bill_total",                      # the name the model will use
        # what it does, in words
        "description": ("Work out the exact bill for an order at Maya's Chai "
                        "Corner, with the oat milk extra and any discount."),
        "parameters": {                            # the inputs, as a JSON schema
            "type": "object",                      # a set of named inputs
            "properties": {                        # one entry per input
                "items": {                         # the list of things ordered
                    "type": "array",               # a list
                    "description": "Every item ordered and how many of it.",   # in words
                    "items": {"type": "object",    # each one is an object with
                              "properties": {"item": {"type": "string"},  # a name
                                             # and a count
                                             "quantity": {"type": "integer"}},
                              "required": ["item", "quantity"]}},   # both needed
                "oat_milk_cups": {                 # an optional number
                    "type": "integer",             # a whole number
                    # in words
                    "description": "How many chais are made with oat milk."}},
            "required": ["items"]}}}               # items must always be given

messages = [{"role": "user", "content": ORDER}]    # the same office order
response = client.chat.completions.create(         # this time, offer the tool
    model=MODEL, messages=messages, tools=[BILL_TOOL])   # the tool's description
message = response.choices[0].message              # what the model sent back
print("finish reason:", response.choices[0].finish_reason)   # why it stopped
print("text:", message.content)                    # any words it wrote
call = message.tool_calls[0]                       # the call it wants us to make
print("tool:", call.function.name)                 # which tool
show("arguments: " + call.function.arguments)      # with which inputs, as JSON


# The Call and Response Loop

import json                                        # turns JSON text into Python

arguments = json.loads(call.function.arguments)    # the inputs as a dictionary
result = bill_total(**arguments)                   # run the real function
print("result:", result)                           # what the function gave back
messages.append(message.model_dump(exclude_none=True))   # the model's request
messages.append({"role": "tool",                   # our answer to that request
                 "tool_call_id": call.id,          # which call it answers
                 "content": json.dumps(result)})   # the result, as JSON text
final = client.chat.completions.create(            # ask the model again
    model=MODEL, messages=messages, tools=[BILL_TOOL])   # with the result now included
show(final.choices[0].message.content)             # its answer to the customer

# the standing rules for the bot
RULES = ("You are the helper at Maya's Chai Corner. Always use a tool for "
         "prices, bills, sums and weather, and never work out numbers yourself. "
         "On rainy days every hot chai comes with a free ginger biscuit. "
         "Answer in one or two short sentences.")  # standing rules for the bot

# the call and response loop
def chat_with_tools(question, tools, functions, max_steps=5, trace=True):
    messages = [{"role": "system", "content": RULES},    # the rules
                {"role": "user", "content": question}]   # the customer
    for step in range(max_steps):                  # never loop forever
        response = client.chat.completions.create( # ask the model
            model=MODEL, messages=messages, tools=tools)  # tools on offer
        message = response.choices[0].message      # the model's turn
        if not message.tool_calls:                 # no tool wanted:
            return message.content                 # this is the final answer
        messages.append(message.model_dump(exclude_none=True))   # keep its request
        for call in message.tool_calls:            # it may ask for several at once
            args = json.loads(call.function.arguments)   # the inputs
            try:                                   # the call may still go wrong
                result = functions[call.function.name](**args)   # run it
            except Exception as error:             # bad inputs, for example
                result = {"error": f"{type(error).__name__}: {error}"}   # tell the model
            if trace:                              # show what happened
                # step, tool, inputs, result
                print(textwrap.fill(f"step {step + 1}: {call.function.name}"
                                    f"({args}) -> {result}", 78,
                                    initial_indent="  ", subsequent_indent="    "))
            messages.append({"role": "tool", "tool_call_id": call.id,   # answer the call
                             "content": json.dumps(result)})   # send the result
    # gave up after max_steps
    return "Sorry, I could not finish that. Please ask at the counter."

TOOLS = [BILL_TOOL]                                # the descriptions for the model
FUNCTIONS = {"bill_total": bill_total}             # name -> the real function
# three questions: a bill,
for question in ["Two masala chai with oat milk and a muffin, please. How much?",
                 "Are you open on Sundays?",       # needs no tool at all
                 "Three coffees and a granola, how much is that?"]:   # not on the menu
    print("Q:", question)                          # the question
    show("A: " + chat_with_tools(question, TOOLS, FUNCTIONS)); print()   # the answer


# A Model That Can Check the Weather or Do Math

import requests                                    # fetches pages from the web

# weather code -> words
CODES = {0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
         45: "fog", 51: "light drizzle", 61: "light rain", 63: "rain",   # more codes
         65: "heavy rain", 80: "rain showers", 95: "thunderstorm"}   # a few codes

def get_weather(city):                             # live weather from Open-Meteo
    try:                                           # the internet can fail
        # city -> map position
        place = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                             params={"name": city, "count": 1},   # find the city
                             timeout=10).json()    # wait at most 10 seconds
        if not place.get("results"):               # no such place
            return {"error": f"no place called {city}"}   # say so
        p = place["results"][0]                    # the best match
        # position -> weather
        now = requests.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": p["latitude"], "longitude": p["longitude"],   # where
            "current": "temperature_2m,precipitation,weather_code"},  # what
            timeout=10).json()["current"]          # the weather right now
    except requests.RequestException:              # no connection, or too slow
        return {"error": "the weather service did not answer"}   # say so
    return {"place": f"{p['name']}, {p['country']}",          # where
            "temperature_c": now["temperature_2m"],          # how warm
            "rain_mm": now["precipitation"],                 # rain in the last hour
            # the sky in words
            "sky": CODES.get(now["weather_code"], f"code {now['weather_code']}")}

print(get_weather("London"))                         # try it directly

import ast, operator                               # read a sum safely, without eval

# sign -> what it does
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Pow: operator.pow}   # the only allowed signs

def calculate(expression):                         # exact arithmetic for the model
    def walk(node):                                # work out one piece of the sum
        # a plain number?
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value                      # a plain number
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:   # an allowed sum?
            # work out both sides
            return OPS[type(node.op)](walk(node.left), walk(node.right))
        raise ValueError("only numbers and + - * / ** are allowed")   # refuse
    try:                                           # anything else is refused
        # read and work out
        return {"result": walk(ast.parse(expression, mode="eval").body)}
    except Exception as error:                     # a bad or unsafe expression
        return {"error": str(error)}               # say what went wrong

print(calculate("2250 * 18 / 100"))                # a percentage
print(calculate("__import__('os').remove('handbook.md')"))   # a dangerous request

WEATHER_TOOL = {"type": "function", "function": {  # the weather tool's description
    "name": "get_weather",                         # its name
    "description": "Get the weather right now in a city.",   # what it does
    "parameters": {"type": "object",               # its inputs
                   "properties": {"city": {"type": "string",
                                           "description": "A city name, like London"}},
                   "required": ["city"]}}}         # city is needed
CALC_TOOL = {"type": "function", "function": {     # the calculator's description
    "name": "calculate",                           # its name
    # what it does
    "description": "Work out an arithmetic expression exactly, like 12 * (3 + 4).",
    "parameters": {"type": "object",
                   "properties": {"expression": {"type": "string"}},   # one text input
                   "required": ["expression"]}}}   # which is needed

TOOLS = [BILL_TOOL, WEATHER_TOOL, CALC_TOOL]       # all three on offer
FUNCTIONS = {"bill_total": bill_total, "get_weather": get_weather,   # name -> function
             "calculate": calculate}               # and the code behind each

# weather and a rule
for question in ["Is it raining in Lisbon right now? Do I get anything free?",
                 "Is it warmer in London or in Sydney at the moment?",   # two cities
                 # a percentage
                 "If the bill is 2250 coins, what is an 18 percent tip?"]:
    print("Q:", question)                          # the question
    show("A: " + chat_with_tools(question, TOOLS, FUNCTIONS)); print()   # the answer

totals = Counter()                                 # answers with tools this time
for _ in range(8):                                 # the same 8 tries as before
    # the same instruction as before, asking for just the number
    reply = chat_with_tools(ORDER + " Reply with just the number of coins.",
                            TOOLS, FUNCTIONS, trace=False)   # quietly
    numbers = re.findall(r"\d[\d,.]*", reply)      # every number in the reply
    totals[numbers[-1].replace(",", "")] += 1      # the last one is the answer
print(totals)                                      # each answer and its count


# Practice and Review


# What Comes Next
