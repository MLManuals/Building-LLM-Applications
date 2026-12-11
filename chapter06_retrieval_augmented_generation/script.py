"""Chapter 6: Retrieval Augmented Generation -- code from the book, run top to bottom."""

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

# the chai shop's handbook, written in Chapter 4
import os, urllib.request                           # files and downloads
if not os.path.exists("handbook.md"):              # not here yet?
    urllib.request.urlretrieve("https://raw.githubusercontent.com/MLManuals/Building-LLM-Applications/main/chapter06_retrieval_augmented_generation/handbook.md", "handbook.md")
print(open("handbook.md").read()[:60])            # the start of the handbook


# The RAG Pipeline End to End

from openai import OpenAI                          # the client that sends requests
import textwrap                                    # for wrapping long answers

client = OpenAI(                                   # a client for the model's service
    api_key=os.environ["LLM_API_KEY"],     # your key, read from Secrets
    base_url=os.environ["LLM_BASE_URL"],           # the address chosen in Step 0
    max_retries=6)                                 # retry temporary errors
MODEL = os.environ["LLM_MODEL"]                    # chosen in Step 0

def show(text):                                    # prints an answer neatly
    print(textwrap.fill(text.strip(), width=78))   # wrapped at 78 letters

def ask_model(messages):                           # one call to the model
    response = client.chat.completions.create(     # send the messages
        model=MODEL, messages=messages)            # to our model
    return response.choices[0].message.content     # the text of the reply

# the customer's question, sent with no handbook at all
question = "How much extra does oat milk cost at Maya's Chai Corner?"
show(ask_model([{"role": "user", "content": question}]))   # ask and print


# Building a Simple RAG System

def handbook_chunks(path):                         # one chunk per paragraph or table
    chunks, section = [], ""                       # the results, current heading
    for block in open(path).read().split("\n\n"):  # pieces between blank lines
        block = block.strip()                      # drop stray line breaks
        if not block or block.startswith("# "):    # empty, or the title
            continue                               # so skip it
        if block.startswith("## "):                # a section heading
            section = block[3:]                    # remember it
            continue                               # it is not a chunk itself
        if not block.startswith("|"):              # a paragraph, not a table
            block = " ".join(block.split())        # put it on one line
        chunks.append({"text": block, "section": section})   # keep it
    return chunks                                  # every chunk, in order

CHUNKS = handbook_chunks("handbook.md")            # the file from Chapter 4
print(len(CHUNKS), "chunks")                       # how many there are
print(CHUNKS[3]["section"], "|", CHUNKS[3]["text"][:46])   # one example

import chromadb                                    # the vector database
from sentence_transformers import SentenceTransformer   # local embedding models

embedder = SentenceTransformer("all-MiniLM-L6-v2") # small, free, runs locally
texts = [c["text"] for c in CHUNKS]                # the words of every chunk
db = chromadb.Client().create_collection(          # a collection held in memory
    "handbook", configuration={"hnsw": {"space": "cosine"}})   # cosine scores
db.add(ids=[f"chunk{i}" for i in range(len(CHUNKS))],    # chunk0, chunk1, ...
       embeddings=embedder.encode(texts, normalize_embeddings=True),  # vectors
       documents=texts,                            # the text itself
       metadatas=[{"section": c["section"]} for c in CHUNKS])   # its section
print(db.count(), "chunks stored")                 # check they all went in

def retrieve(question, k=3):                       # the k best chunks for a question
    q = embedder.encode(question, normalize_embeddings=True)   # its vector
    r = db.query(query_embeddings=[q], n_results=k)            # search
    return [{"text": t, "section": m["section"]}   # text and section of each
            for t, m in zip(r["documents"][0], r["metadatas"][0])]   # result

# the two best chunks for one question
for c in retrieve("Are you open on New Year's Day?", k=2):
    print(c["section"], "|", c["text"][:62])       # section and start of text

# the standing rules: use only the extracts, admit gaps, cite sources
RULES = ("You are the helper at Maya's Chai Corner. Answer the customer using "
         "only the handbook extracts you are given. If they do not contain the "
         "answer, say you are not sure and suggest asking at the counter. "
         "Answer in one or two short sentences, then give the numbers of the "
         "extracts you used in square brackets, like [2].")   # the standing rules

def build_prompt(question, chunks):                # the messages for the model
    extracts = "\n\n".join(f"[{n}] ({c['section']}) {c['text']}"   # numbered
                           for n, c in enumerate(chunks, start=1)) # from 1
    return [{"role": "system", "content": RULES},  # how to behave
            {"role": "user", "content":            # the extracts, then the question
             f"Handbook extracts:\n\n{extracts}\n\nQuestion: {question}"}]

q = "Are you open on New Year's Day?"                      # an example question
messages = build_prompt(q, retrieve(q, 2))         # its prompt, with two chunks
for line in messages[1]["content"].split("\n"):    # the user message, line by line
    print(textwrap.fill(line, 78))                 # wrapped to fit the page

def rag(question, k=3):                            # the whole pipeline
    chunks = retrieve(question, k)                 # 1. retrieve
    messages = build_prompt(question, chunks)      # 2. augment the prompt
    return ask_model(messages), chunks             # 3. generate the answer

for question in ["How much extra does oat milk cost?",   # four questions,
                 "Are you open on New Year's Day?",              # the last one about
                 "How far away will you deliver?",       # something the handbook
                 "Do you sell coffee?"]:                 # never mentions
    answer, chunks = rag(question)                 # run the pipeline
    print("Q:", question)                          # the question
    show("A: " + answer)                           # the answer
    print("   from:", ", ".join(c["section"] for c in chunks), "\n")   # sources


# Why RAG Answers Go Wrong

# (question, words its chunk must hold, words a right answer may use)
TESTS = [
    ("How much extra does oat milk cost?", "10 coins extra", ["10"]),     # price
    ("Does the granola have nuts in it?", "cooked with peanuts", ["peanut"]), # nuts
    # hours
    ("Are you open on New Year's Day?", "closed on New Year's Day", ["closed"]),
    ("Can I pay by cheque?", "do not accept cheques", ["not", "n't"]),     # paying
    ("Is there a discount for a really big office order?", "10 percent off",
     ["10 percent", "10%"]),                                               # orders
    ("How far away will you deliver?", "within 2 km",
     ["2 km", "2km", "kilomet"]),                                          # area
    ("What do you do with muffins you don't sell?", "night shelter",
     ["shelter"]),                                                         # food
    ("How long can milk be left out?", "more than two hours",
     ["two hours", "2 hours"]),                                            # safety
    ("How much is a ginger chai?", "Ginger chai | 25", ["25"]),            # table
    ("Can I charge my phone?", "two charging points", ["charging"]),       # seats
    ("Can I bring my dog?", "Dogs are welcome", ["bench", "outside"]),     # dogs
    ("Is anything free when it rains?", "free ginger biscuit",
     ["biscuit"]),                                                         # rain
    ("What does a new helper do on the first day?", "watching Leo",
     ["ravi"]),                                                            # staff
    ("How do I settle a monthly account?", "first Sunday of every month",
     ["first sunday"])]                                                    # accounts

# the many ways a right answer can say there is no wifi
WIFI = ["no wi", "not have wi", "n't have wi", "no internet", "not offer wi",
        "n't offer wi"]                            # end of the list
TESTS += [                                         # ten harder questions
    ("Do you take Google Pay?", "contactless", ["contactless"]),      # paying
    ("I'm vegan, what can I put in my chai?", "oat milk", ["oat"]),        # diet
    ("Is the muffin safe for coeliacs?", "contains gluten",
     ["gluten", "wheat"]),                                                 # gluten
    ("Can I get Wi-Fi there?", "no wifi", WIFI),                           # seating
    ("When do you shut on a Sunday?", "9 pm", ["9"]),                      # hours
    ("Will you be open late during the monsoon?", "open an hour late",
     ["late"]),                                                            # rain
    ("Is there room for a group of fifteen?", "twelve seats",
     ["twelve", "12"]),                                                    # seats
    ("How old is the shop?", "2019", ["2019"]),                            # story
    ("What's in the masala chai?", "cardamom and cloves",
     ["cardamom", "clove"]),                                               # menu
    ("Is the toast salty?", "salted butter", ["salted"])]              # diet
print(len(TESTS), "test questions")                # 14 easy plus 10 harder

def evaluate(get_chunks, label):                   # run every test question
    found = right = unsure = 0                     # three running counts
    misses = []                                    # questions answered wrongly
    for question, chunk_words, answer_words in TESTS:   # one test at a time
        chunks = get_chunks(question)              # the retrieved chunks
        found += any(chunk_words in " ".join(c["text"].split())   # right chunk
                     for c in chunks)              # among those retrieved?
        answer = ask_model(build_prompt(question, chunks)).lower()   # the reply
        ok = any(w in answer for w in answer_words)   # does it use the fact?
        right += ok                                # count a right answer
        unsure += "not sure" in answer             # did it admit it did not know?
        if not ok:                                 # a wrong answer
            misses.append(question)                # remember which question
    print(f"{label}: right chunk retrieved {found}/24, answer right {right}/24,"
          f" said not sure {unsure}")              # the three counts
    return misses                                  # the questions it got wrong

misses1 = evaluate(lambda q: retrieve(q, k=1), "1 chunk ")   # one chunk each
misses3 = evaluate(lambda q: retrieve(q, k=3), "3 chunks")   # three chunks each
show("wrong with 1 chunk: " + "; ".join(misses1))  # which questions failed
show("wrong with 3 chunks: " + "; ".join(misses3)) # and with three chunks

q = "How much is a masala chai made with oat milk?"   # needs two facts at once
for k in [1, 3]:                                   # one chunk, then three
    answer, chunks = rag(q, k)                     # run the pipeline
    sources = ", ".join(c["section"] for c in chunks)   # where the chunks came from
    print(f"{k} chunk(s) from:", sources)          # list them
    show("A: " + answer); print()                  # the answer, then a gap

# weaker rules, to compare against the strict ones
LOOSE = "You are the helper at Maya's Chai Corner. Use the extracts to help."
for question in ["Is the granola gluten free?", "Do you sell coffee?"]:   # two tests
    chunks = retrieve(question, 3)                 # the same chunks both times
    strict = ask_model(build_prompt(question, chunks))   # with the strict rules
    loose_prompt = build_prompt(question, chunks)  # the same messages...
    loose_prompt[0]["content"] = LOOSE             # ...but with loose rules
    loose = ask_model(loose_prompt)                # ask again
    print("Q:", question)                          # the question
    show("strict: " + strict)                      # answer with strict rules
    show("loose:  " + loose); print()              # answer with loose rules

# the strict rules plus one extra rule about allergies and diets
SAFE = RULES + (" Never tell a customer that food is safe for an allergy or"
                " a diet unless an extract says so in plain words.")   # one more
for question in ["Is the granola gluten free?",       # the question from before
                 "Is the muffin safe for coeliacs?"]:   # and one the handbook covers
    messages = build_prompt(question, retrieve(question, 3))   # as before...
    messages[0]["content"] = SAFE                  # ...with the extra rule
    print("Q:", question)                          # the question
    show("A: " + ask_model(messages))              # the answer


# Improving Retrieval Quality

import re                                          # for splitting text into words
from rank_bm25 import BM25Okapi                    # a classic keyword search

words = lambda text: re.findall(r"\w+", text.lower())   # lower case words only
bm25 = BM25Okapi([words(c["text"]) for c in CHUNKS])     # index every chunk

def keyword_search(question, k=3):                 # chunks sharing the most words
    scores = bm25.get_scores(words(question))      # one score per chunk
    best = sorted(range(len(CHUNKS)), key=lambda i: -scores[i])[:k]   # top k
    return [CHUNKS[i] for i in best]               # those chunks

q = "Can I pay by cheque?"                         # one example question
print("keyword:", keyword_search(q, 1)[0]["section"])   # keyword search's pick
print("vector: ", retrieve(q, 1)[0]["section"])    # vector search's pick

def hybrid(question, k=3, pool=10):                # mix the two rankings
    ranked = {}                                    # chunk text -> combined score
    for results in [retrieve(question, pool),      # the vector ranking
                    keyword_search(question, pool)]:   # and the keyword ranking
        for rank, c in enumerate(results):         # rank 0 is the best
            score = 1 / (60 + rank)                # reciprocal rank fusion
            ranked[c["text"]] = ranked.get(c["text"], 0) + score   # add it up
    best = sorted(ranked, key=lambda t: -ranked[t])[:k]   # highest combined
    return [c for t in best for c in CHUNKS if c["text"] == t]   # as chunks

from sentence_transformers import CrossEncoder     # reads question and chunk together

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")   # free, local

def rerank(question, k=1, pool=5):                 # look wide, then choose carefully
    candidates = retrieve(question, pool)          # five chunks by vector search
    pairs = [(question, c["text"]) for c in candidates]   # question with each
    scores = reranker.predict(pairs)               # a relevance score per pair
    order = sorted(range(pool), key=lambda i: -scores[i])  # best score first
    return [candidates[i] for i in order[:k]]      # the k best after reranking

# a question that plain vector search got wrong
for c in rerank("What does a new helper do on the first day?", k=1):
    print(c["section"], "|", c["text"][:60])       # the chunk it chose

def first_hits(get_chunks):                        # is the right chunk ranked first?
    hits = 0                                       # questions with a right first
    for question, chunk_words, _ in TESTS:         # every test question
        first = get_chunks(question)[0]["text"]    # the top chunk
        hits += chunk_words in " ".join(first.split())   # does it hold the fact?
    return hits                                    # how many were right

# the four searches, side by side on the same questions
for name, method in [("vector  ", retrieve), ("keyword ", keyword_search),
                     ("hybrid  ", hybrid), ("reranked", rerank)]:   # four ways
    print(name, first_hits(method), "of 24 first") # how often each was right

misses_rr = evaluate(lambda q: rerank(q, k=1), "1 chunk, reranked")   # one each
show("wrong: " + "; ".join(misses_rr))             # which questions failed


# Practice and Review


# What Comes Next
