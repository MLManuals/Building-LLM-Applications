"""Chapter 3: Embeddings for Retrieval -- code from the book, run top to bottom."""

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


# Turning Text into Searchable Vectors

# Maya's shop handbook: sixteen short notes, one fact in each
NOTES = [
    "Masala chai is brewed with black tea, milk, sugar, ginger, cardamom and cloves.",
    ("For customers who avoid milk, we can make any chai with oat milk "
     "for 10 coins extra."),
    ("Muffins are made with blueberries and lemon, and are baked fresh "
     "every morning."),
    "Toast is a thick slice of bread spread with salted butter.",
    "The shop opens at 7 am and closes at 9 pm, every day including Sundays.",
    "We accept cash, cards and contactless payments at the counter.",
    "Orders of more than 20 cups for offices must be placed a day in advance.",
    "Ginger biscuits are sold in small packs for 10 coins each.",
    "Our cardamom chai uses green cardamom pods crushed fresh for every pot.",
    "Free drinking water is available for every customer.",
    "The muffin batter is made from wheat flour, so it contains gluten.",
    "On rainy days we give a free biscuit with every hot chai.",
    "Ginger chai is made with fresh ginger root and is popular on cold mornings.",
    "There are only twelve seats, so large groups usually take their order away.",
    "There is no wifi in the shop.",
    "Muffins left at closing time are given to the night shelter nearby.",
]
print(len(NOTES), "notes")                         # check the count

# ten questions customers really ask, each with the position of the note
# that answers it (Python counts positions from 0)
QUESTIONS = [
    ("Do you have anything without dairy?", 1),
    ("What time do you shut?", 4),
    ("Can I pay with my phone?", 5),
    ("Is there internet I can use?", 14),
    ("I need tea for 30 colleagues tomorrow.", 6),
    ("Can someone with a wheat allergy eat the muffins?", 10),
    ("What goes into the masala chai?", 0),
    ("What happens to food you do not sell?", 15),
    ("Where can my group of fifteen sit?", 13),
    ("Is anything free when it rains?", 11)]

import re                                          # for splitting text into words

# small words that appear everywhere and tell us nothing
SKIP = {"the", "a", "an", "is", "are", "and", "of", "to", "in", "for",
        "with", "can", "i", "you", "do", "what", "my", "it", "we", "there"}

def words(text):                                   # the useful words in a text
    # lower case, keep runs of letters only, then drop the small words
    return set(re.findall(r"[a-z]+", text.lower())) - SKIP

def keyword_search(question):                      # the note sharing most words
    # for every note, count the words it shares with the question
    scores = [len(words(question) & words(note)) for note in NOTES]
    # the position of the note with the highest count
    best = max(range(len(NOTES)), key=lambda i: scores[i])
    return best, scores[best]                      # the note and its count

hits = 0                                           # questions answered correctly
for question, right in QUESTIONS:                  # every question in turn
    best, shared = keyword_search(question)        # the best note by keywords
    ok = best == right and shared > 0              # right note, real overlap
    hits += ok                                     # True counts as 1
    print(f"{'yes' if ok else 'NO ':3s} {shared} shared  {question}")
print(hits, "of", len(QUESTIONS), "found")         # the final score

# !pip install -q sentence-transformers   # the library for embedding models

from sentence_transformers import SentenceTransformer   # embedding models

model = SentenceTransformer("all-MiniLM-L6-v2")    # small, free, runs locally
vector = model.encode("Do you have anything without dairy?")   # text -> numbers
print(vector.shape)                                # how many numbers
print(vector[:6].round(3))                         # the first six of them


# Measuring Similarity

import numpy as np                                 # fast maths on lists of numbers

# three tiny made up "embeddings" with only two numbers each
tea    = np.array([0.9, 0.2])                      # points mostly one way
coffee = np.array([0.8, 0.4])                      # a similar direction
rain   = np.array([0.1, 0.95])                     # a very different direction

def cosine(a, b):                                  # how alike two directions are
    # the dot product, divided by both lengths
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

print(round(cosine(tea, coffee), 2), round(cosine(tea, rain), 2))

from sentence_transformers.util import cos_sim     # cosine similarity

# pairs of sentences: similar meanings, a mismatch, a shared word, a "not"
pairs = [("Do you have anything without dairy?",
          "We can make any chai with oat milk for customers who avoid milk."),
         ("What time do you shut?", "The shop closes at 9 pm."),
         ("What time do you shut?", "Muffins are baked fresh every morning."),
         ("I went to the bank to get cash.", "We sat on the river bank."),
         ("I love masala chai.", "I do not love masala chai.")]
for a, b in pairs:                                 # each pair in turn
    va, vb = model.encode([a, b])                  # one vector for each
    print(f"{cos_sim(va, vb).item():.2f}  {a}")    # the score and one sentence
    print(f"      {b}")                            # the other sentence below

note_vectors = model.encode(NOTES)                 # all sixteen notes at once
print(note_vectors.shape)                          # 16 notes, 384 numbers each

def search(question, k=3):                         # the k most similar notes
    q = model.encode(question)                     # the question as a vector
    scores = cos_sim(q, note_vectors)[0]           # one score for every note
    best = scores.argsort(descending=True)[:k]     # positions of the top k
    return [(int(i), float(scores[i])) for i in best]   # (position, score)

for i, score in search("Do you have anything without dairy?"):
    print(f"{score:.2f} {NOTES[i]}")               # score, then the note

hits = 0                                           # questions answered correctly
for question, right in QUESTIONS:                  # every question in turn
    best, score = search(question, k=1)[0]         # the single best note
    hits += best == right                          # True counts as 1
    print(f"{'yes' if best == right else 'NO ':3s} {score:.2f}  {question}")
print(hits, "of", len(QUESTIONS), "found")         # the final score

# the two questions it got wrong, with the two best notes for each
for question in ["Is anything free when it rains?",
                 "What happens to food you do not sell?"]:
    print(question)                                # the question
    for i, score in search(question, k=2):         # its two best notes
        print(f"  {score:.2f} {NOTES[i]}")


# Choosing an Embedding Model

import time                                        # for timing each model

def evaluate(embed):                               # embed: texts -> vectors
    start = time.time()                            # time the whole job
    notes = np.array(embed(NOTES))                 # every note as a vector
    qs = np.array(embed([q for q, _ in QUESTIONS]))   # every question too
    seconds = time.time() - start                  # how long it took
    scores = cos_sim(qs, notes)                    # 10 questions x 16 notes
    top1 = top3 = 0                                # right at rank 1, in top 3
    for row, (_, right) in zip(scores, QUESTIONS): # one row per question
        order = row.argsort(descending=True).tolist()   # best note first
        top1 += order[0] == right                  # was the best one right?
        top3 += right in order[:3]                 # was it in the top three?
    return notes.shape[1], top1, top3, seconds     # numbers, scores, time

# three free models that run on your own computer
for name in ["all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5", "all-mpnet-base-v2"]:
    m = SentenceTransformer(name)                  # downloads on first use
    size = sum(p.numel() for p in m.parameters()) / 1e6    # millions of weights
    dims, top1, top3, secs = evaluate(m.encode)    # test it on our questions
    print(f"{name:24s} {size:4.0f}M  {dims:4d} numbers  top1 {top1}/10  "
          f"top3 {top3}/10")

if "generativelanguage" not in os.environ["LLM_BASE_URL"]:   # needs Gemini
    print("This cell uses Gemini's embedding model, so it needs a Gemini key.")
else:
    from openai import OpenAI                          # the same client as before

    client = OpenAI(api_key=os.environ["LLM_API_KEY"],     # your key
                    base_url=os.environ["LLM_BASE_URL"],# the address chosen in Step 0
                    max_retries=6)                     # retry temporary errors

    def gemini_embed(texts):                           # texts -> vectors, by API
        r = client.embeddings.create(model="gemini-embedding-001", input=texts)
        return [d.embedding for d in r.data]           # one vector per text

    dims, top1, top3, secs = evaluate(gemini_embed)    # the same test
    print(f"{'gemini-embedding-001':24s}   API  {dims:4d} numbers  top1 {top1}/10  "
          f"top3 {top3}/10")


# From Words to Documents

handbook = " ".join(NOTES)                         # all sixteen notes as one text
book_vector = model.encode(handbook)               # one vector for everything
print(f"{'best note':>9s} {'handbook':>9s}  question")       # the heading
for question, right in QUESTIONS[:5]:              # the first five questions
    q = model.encode(question)                     # the question as a vector
    best = cos_sim(q, note_vectors)[0][right].item()   # the right note alone
    whole = cos_sim(q, book_vector).item()             # the whole handbook
    print(f"{best:9.2f} {whole:9.2f}  {question}")

# a short welcome story, the way a real handbook begins
WELCOME = ("Maya's Chai Corner began in 2019 as a single stove on a busy "
           "street corner, where Maya sold chai to bus drivers and students "
           "before sunrise. Word spread quickly, and within a year she had "
           "rented the small shop next door, painted it bright yellow and "
           "added muffins made from her grandmother's recipe. Today the shop "
           "serves more than three hundred cups on a busy day, and many of the "
           "customers who stood at that first stove still come every morning. "
           "This handbook collects the facts every helper in the shop should "
           "know, so that every customer gets the same friendly and correct "
           "answer, whoever happens to be behind the counter that day.")
long_book = WELCOME + " " + handbook               # the welcome, then the notes
print(model.max_seq_length)                        # the most tokens it reads
# count the word pieces the model would see
print(len(model.tokenizer.tokenize(long_book)), "tokens in the long handbook")

pieces = model.tokenizer.tokenize(long_book)       # the text as word pieces
# word pieces 240 to 253: the last ones that fit, after two special tokens
last_read = model.tokenizer.convert_tokens_to_string(pieces[240:254])
print("...", last_read)                            # the last words it reads

without_end = WELCOME + " " + " ".join(NOTES[:10])   # drop the last six notes
# compare the full long handbook with the one missing its last six notes
same = cos_sim(model.encode(long_book), model.encode(without_end)).item()
print(f"{same:.4f}")                               # how alike the two vectors are


# Practice and Review


# What Comes Next
