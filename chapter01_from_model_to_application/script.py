"""Chapter 1: From Model to Application -- code from the book, run top to bottom."""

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


# What an LLM Application Actually Is

# install the openai library (quietly, without a long log)
# !pip install -q openai

from openai import OpenAI           # the client that sends our requests

# create a client that talks to Claude, using your key
client = OpenAI(
    api_key=os.environ["LLM_API_KEY"],   # your key, read from Secrets
    # the address of Claude's service, which speaks the OpenAI format
    base_url=os.environ["LLM_BASE_URL"],           # the address chosen in Step 0
)
MODEL = os.environ["LLM_MODEL"]                    # chosen in Step 0

import textwrap                    # Python's built in tool for wrapping text

def show(text):
    # treat every line break in the answer as the start of a new paragraph
    for paragraph in text.strip().split("\n"):
        # wrap the paragraph at 76 characters and print it
        print(textwrap.fill(paragraph, width=76))

# send one request to the model and wait for its answer
response = client.chat.completions.create(
    model=MODEL,                     # which model should answer
    # the conversation so far: a single message from the user
    messages=[{"role": "user",
               "content": "In one sentence, what is a cup of chai?"}],
)
# the answer text sits inside the first choice the model returns
show(response.choices[0].message.content)

print(response.model)                     # the model that answered
print(response.choices[0].finish_reason)  # why it stopped writing
print(response.usage.prompt_tokens,       # tokens in your question
      response.usage.completion_tokens)   # tokens in the model's answer

# the same question, which we will send three times
question = [{"role": "user",
             "content": "Name one snack that goes well with chai. Two words at most."}]
for i in range(3):                                  # repeat three times
    r = client.chat.completions.create(model=MODEL, messages=question)
    print(i + 1, r.choices[0].message.content.strip())   # number and answer


# Calling the API Reliably

# Claude's address, stored once so that later lines stay short
BASE_URL = os.environ["LLM_BASE_URL"]
# a tiny request that we can send many times
hello = [{"role": "user", "content": "Say hello in three words."}]

# a client with a fake key, and with automatic retries switched off
bad = OpenAI(api_key="this-is-not-a-real-key", base_url=BASE_URL,
             max_retries=0)
try:                                        # try to send the request
    bad.chat.completions.create(model=MODEL, messages=hello)
except Exception as e:                      # if it fails, catch the error
    print(type(e).__name__)                 # the kind of error
    print(e.status_code)                    # the status code from the server

# a client with your real key, automatic retries still switched off
raw = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=BASE_URL,
             max_retries=0)
try:
    # ask for a model whose name does not exist
    raw.chat.completions.create(model="claude-chai-pro", messages=hello)
except Exception as e:
    print(type(e).__name__)                 # the kind of error
    print(e.status_code)                    # the status code from the server

# a request that needs a long answer
story = [{"role": "user", "content": "Write a 500 word story about a chai shop."}]
try:
    # give the model only half a second to answer
    raw.chat.completions.create(model=MODEL, messages=story, timeout=0.5)
except Exception as e:
    print(type(e).__name__)                 # the kind of error

from collections import Counter      # a dictionary that counts things

results = Counter()                  # every count starts at zero
for i in range(20):                  # send 20 requests, one after another
    try:
        raw.chat.completions.create(model=MODEL, messages=hello)
        results["ok"] += 1           # it worked: count one success
    except Exception as e:
        # it failed: count it under its error name and status code
        results[f"{type(e).__name__} ({e.status_code})"] += 1
print(results)                       # show all the counts

import time, random                  # for waiting, and for random jitter
# the four kinds of error that are worth trying again
from openai import (RateLimitError, InternalServerError,
                    APITimeoutError, APIConnectionError)

# keep them together, so one line can catch all four
RETRYABLE = (RateLimitError, InternalServerError,
             APITimeoutError, APIConnectionError)

def ask(messages, model=MODEL, tries=6, timeout=30):
    wait = 2                                    # the first wait is 2 seconds
    for attempt in range(1, tries + 1):         # attempt 1, 2, 3 and so on
        try:
            # send the request, giving the model up to `timeout` seconds
            return raw.chat.completions.create(model=model, messages=messages,
                                               timeout=timeout)
        except RETRYABLE as e:                  # a temporary failure
            if attempt == tries:                # no attempts left:
                raise                           # pass the error on
            pause = wait + random.uniform(0, 1)     # the wait, plus jitter
            # report what went wrong and how long we will wait
            print(f"  attempt {attempt}: {type(e).__name__}, waiting {pause:.1f}s")
            time.sleep(pause)                   # wait before the next try
            wait = wait * 2                     # double the next wait

start = time.time()                  # note the time we started
for i in range(20):                  # the same 20 requests as before
    ask(hello)                       # ask waits and retries when it must
# print how long all 20 answers took
print(f"20 answers in {time.time() - start:.0f} seconds")

start = time.time()                  # note the time we started
try:
    # every attempt is too short for a long story, so every attempt fails
    ask(story, tries=3, timeout=0.5)
except APITimeoutError:              # after the last attempt, ask gives up
    print(f"gave up after {time.time() - start:.0f} seconds")


# Managing Conversation State

# first request: Maya introduces herself
r1 = ask([{"role": "user",
           "content": "Hi, I am Maya and I run a small chai shop."}])
show(r1.choices[0].message.content)  # print the first answer
print("-" * 40)                      # a dividing line between the two
# second request: a brand new call that knows nothing of the first
r2 = ask([{"role": "user", "content": "What is my name?"}])
show(r2.choices[0].message.content)  # print the second answer

# the whole conversation so far, oldest message first
history = [
    {"role": "user", "content": "Hi, I am Maya and I run a small chai shop."},
    {"role": "assistant", "content": r1.choices[0].message.content},  # its reply
    {"role": "user", "content": "What is my name?"},       # the new question
]
r3 = ask(history)                    # send all three messages in one request
show(r3.choices[0].message.content)  # print the answer

# the rules for the whole conversation, in a system message
history = [{"role": "system", "content": "You help a small chai shop owner. "
            "Answer in at most two sentences."}]
# six questions that the owner asks, one after another
questions = ["How many cups of chai should I prepare for a busy morning?",
             "What is a good price for a cup of masala chai?",
             "Which snack sells best with chai?",
             "How do I keep the chai hot for longer?",
             "Should I offer a sugar free option?",
             "How can I get more customers in the evening?"]
print("turn  messages sent  tokens read")            # the table's heading
for turn, q in enumerate(questions, start=1):        # turns 1 to 6
    history.append({"role": "user", "content": q})   # add the new question
    r = ask(history)                                 # send everything so far
    # add the answer, so that the next turn sees it too
    history.append({"role": "assistant", "content": r.choices[0].message.content})
    # print the turn, the messages sent and the tokens the model read
    print(f"{turn:4d}  {len(history) - 1:13d}  {r.usage.prompt_tokens:11d}")

def trim(history, keep):
    # the system message holds the rules, so it is always kept
    system = [m for m in history if m["role"] == "system"]
    # every other message, still in order
    rest = [m for m in history if m["role"] != "system"]
    # the rules, followed by only the last "keep" messages
    return system + rest[-keep:]

# a conversation whose rule is to keep every answer short
talk = [{"role": "system", "content": "Answer in one short sentence."}]
# Maya gives her name first, then asks three questions about chai
for q in ["Hi, I am Maya and I run a small chai shop.",
          "What is the best tea for masala chai?",
          "How much ginger should I add per cup?",
          "Should I boil the milk first?"]:
    talk.append({"role": "user", "content": q})            # add the question
    answer = ask(talk).choices[0].message.content          # get the answer
    talk.append({"role": "assistant", "content": answer})  # add the answer
talk.append({"role": "user", "content": "What is my name?"})   # the test
print(len(talk), "messages in the full history")
# ask once with the full history...
show("full:    " + ask(talk).choices[0].message.content)
# ...and once with only the system message and the last four messages
show("trimmed: " + ask(trim(talk, keep=4)).choices[0].message.content)


# A First Simple Chatbot

# the chatbot's rules and the shop's facts, written as one long string
MENU = """You are the friendly helper at Maya's Chai Corner, a small tea shop.
Menu: masala chai 30 coins, ginger chai 30 coins, cardamom chai 35 coins,
muffin 20 coins, toast 25 coins, ginger biscuits 10 coins.
Open 7 am to 9 pm every day.
Answer in at most two short sentences. If asked about anything that is not
on the menu, say politely that the shop does not have it."""

class ChaiBot:
    def __init__(self, system_prompt, keep=10):
        # the history starts with the rules, in a system message
        self.history = [{"role": "system", "content": system_prompt}]
        self.keep = keep                # how many recent messages to send
        self.tokens_read = 0            # a running total of tokens read

    def chat(self, user_text):
        # step 1: add the customer's message to the history
        self.history.append({"role": "user", "content": user_text})
        # step 2: send a trimmed copy of the history, with retries
        response = ask(trim(self.history, self.keep))
        reply = response.choices[0].message.content.strip()   # the answer
        # step 3: add the reply, so the next turn remembers it
        self.history.append({"role": "assistant", "content": reply})
        # step 4: add the tokens the model read to the running total
        self.tokens_read += response.usage.prompt_tokens
        return reply                    # step 5: hand the reply back

bot = ChaiBot(MENU)                  # a new chatbot that follows the menu
# five things a customer might say, one after another
for text in ["Hi! What chai do you have?",
             "Two masala chai and one muffin, please. How much is that?",
             "Do you have coffee?",
             "Add one more muffin. What is my new total?",
             "What time do you close?"]:
    print("You:", text)              # show what the customer said
    show("Bot: " + bot.chat(text))   # get the bot's reply and show it
    print()                          # a blank line between turns

print(len(bot.history), "messages kept,",        # messages in the history
      bot.tokens_read, "tokens read in total")   # tokens read over all turns

bot = ChaiBot(MENU)                  # a fresh chatbot
while True:                          # keep chatting until told to stop
    text = input("You: ")            # wait for you to type a message
    if text.lower() in ("bye", "quit"):   # bye or quit ends the chat
        break
    show("Bot: " + bot.chat(text))   # print the bot's reply


# Practice and Review


# What Comes Next
