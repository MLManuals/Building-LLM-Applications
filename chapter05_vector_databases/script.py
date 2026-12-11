"""Chapter 5: Vector Databases -- code from the book, run top to bottom."""


# What a Vector Database Does Differently

from datasets import load_dataset                  # downloads public datasets

# the first 50,000 stories
news = load_dataset("fancyzhx/ag_news", split="train").select(range(50000))
TOPICS = news.features["label"].names              # the four topic names
LABELS = [TOPICS[n] for n in news["label"]]        # each story's topic as a word
print(len(news), "stories, topics:", TOPICS)       # how many, and the topics
print(news["text"][2][:90])                        # one story, as it arrives

import html, re                                    # for tidying text

def clean(text):                                   # tidy one news story
    text = text.replace("\\", " ")                 # backslashes stood for line breaks
    text = re.sub(r" ?#(\d+);", lambda m: chr(int(m.group(1))), text)  # #39; is '
    text = html.unescape(text)                     # &lt; &amp; and friends
    text = re.sub(r"<[^>]*>", " ", text)           # leftover web page tags
    return " ".join(text.split())                  # one space between words

TEXTS = [clean(t) for t in news["text"]]           # every story, tidied
print(TEXTS[2][:90])                               # the same story, tidied

import os                                          # to check whether a file exists
import numpy as np                                 # fast arrays of numbers
from sentence_transformers import SentenceTransformer   # local embedding models

model = SentenceTransformer("all-MiniLM-L6-v2")    # small, free, runs locally
if os.path.exists("news50k.npy"):                  # embedded on an earlier run?
    VECS = np.load("news50k.npy")                  # then just load the numbers
else:                                              # the first run takes minutes
    # embed all 50,000 stories, 128 at a time
    VECS = model.encode(TEXTS, batch_size=128, normalize_embeddings=True)
    np.save("news50k.npy", VECS)                   # keep them for next time
print(VECS.shape, VECS.dtype)                      # stories by numbers per story
print(f"{VECS.nbytes / 1e6:.1f} MB in memory")    # how much space they take

def exact_search(query, vecs, k=5):                # compare with every vector
    q = model.encode(query, normalize_embeddings=True)   # the question's vector
    scores = vecs @ q                              # one score per story at once
    best = np.argsort(-scores)[:k]                 # positions of the k highest
    return best, scores[best]                      # positions and their scores

best, scores = exact_search("Will oil prices go up?", VECS)   # search all 50,000
for i, s in zip(best, scores):                     # each of the five best
    print(f"{s:.2f} {LABELS[i]:8s} {TEXTS[i][:60]}")   # score, topic, text

import time                                        # for timing

# the question's vector
q = model.encode("Will oil prices go up?", normalize_embeddings=True)
for n in [1000, 10000, 50000]:                     # three library sizes
    start = time.perf_counter()                    # the clock before
    for _ in range(100):                           # a hundred searches
        scores = VECS[:n] @ q                      # score the first n stories
        best = np.argsort(-scores)[:5]             # and take the best five
    ms = (time.perf_counter() - start) / 100 * 1000   # milliseconds per search
    print(f"{n:6d} stories: {ms:6.2f} ms per search")   # the time for this size

per_story = ms / 50000                             # time for one story, roughly
for n in [1_000_000, 10_000_000]:                  # a big library and a huge one
    # time and memory for n stories
    print(f"{n:>10,} stories: about {n * per_story / 1000:5.1f} seconds,"
          f" {n * 384 * 4 / 1e9:4.1f} GB of vectors")


# Indexing and Approximate Search

import faiss                                       # Meta's vector search library
faiss.omp_set_num_threads(1)                       # one core, for fair timings

# 1,000 test stories
test = load_dataset("fancyzhx/ag_news", split="test").select(range(1000))
# their vectors, used as questions
QVECS = model.encode([clean(t) for t in test["text"]], normalize_embeddings=True)

flat = faiss.IndexFlatIP(384)                      # exact: compares with every vector
flat.add(VECS)                                     # store the 50,000 vectors
start = time.perf_counter()                        # the clock before
_, TRUE = flat.search(QVECS, 10)                   # the true top 10 for each question
# seconds for 1000 = ms for one
print(f"exact: {(time.perf_counter() - start):.2f} ms per search")

def recall(found):                                 # share of the true top 10 found
    hits = sum(len(set(f) & set(t)) for f, t in zip(found, TRUE))   # true results found
    return hits / TRUE.size                        # TRUE holds 1000 x 10 positions

def timed(index):                                  # search all 1000, then measure
    start = time.perf_counter()                    # the clock before
    _, found = index.search(QVECS, 10)             # ten results per question
    ms = (time.perf_counter() - start)             # seconds for 1000 = ms for one
    return ms, recall(found)                       # speed and recall

cells = faiss.IndexFlatIP(384)                     # finds the nearest cell centre
ivf = faiss.IndexIVFFlat(cells, 384, 256, faiss.METRIC_INNER_PRODUCT)  # 256 cells
start = time.perf_counter()                        # the clock before
ivf.train(VECS)                                    # learn 256 cell centres
ivf.add(VECS)                                      # file each story in its cell
print(f"built in {time.perf_counter() - start:.1f} s")   # how long building took
for nprobe in [1, 4, 16, 64]:                      # how many cells to look in
    ivf.nprobe = nprobe                            # set the number of cells
    ms, r = timed(ivf)                             # measure speed and recall
    # the result for this setting
    print(f"look in {nprobe:2d} cells: {ms:5.2f} ms, recall {r:.3f}")

hnsw = faiss.IndexHNSWFlat(384, 32, faiss.METRIC_INNER_PRODUCT)  # 32 links each
start = time.perf_counter()                        # the clock before
hnsw.add(VECS)                                     # link every story to neighbours
print(f"built in {time.perf_counter() - start:.1f} s")   # how long building took
for ef in [16, 64, 256]:                           # how widely to explore
    hnsw.hnsw.efSearch = ef                        # set how widely to explore
    ms, r = timed(hnsw)                            # measure speed and recall
    # the result for this setting
    print(f"explore {ef:3d}: {ms:5.2f} ms, recall {r:.3f}")


# Metadata Filtering

import chromadb                                    # a vector database

client = chromadb.Client()                         # a database held in memory
news_db = client.create_collection(                # like a table for vectors
    "news", configuration={"hnsw": {"space": "cosine"}})   # HNSW, cosine scores
start = time.perf_counter()                        # the clock before
for s in range(0, 50000, 5000):                    # add in batches of 5,000
    news_db.add(ids=[str(i) for i in range(s, s + 5000)],   # a name for each
                embeddings=VECS[s:s + 5000],       # the numbers
                documents=TEXTS[s:s + 5000],       # the text itself
                metadatas=[{"topic": t} for t in LABELS[s:s + 5000]])  # extra facts
# count and time taken
print(news_db.count(), f"stories added in {time.perf_counter() - start:.0f} s")

def ask(db, question, k=4, where=None):            # search, with an optional filter
    q = model.encode(question, normalize_embeddings=True)  # the question's vector
    r = db.query(query_embeddings=[q], n_results=k, where=where)   # search, filtered
    # each result's text, metadata
    for text, meta, dist in zip(r["documents"][0], r["metadatas"][0],
                                r["distances"][0]):   # and distance
        label = meta.get("topic") or meta.get("section")   # whichever it has
        print(f"  {1 - dist:.2f} {label:10s} {text[:56]}")  # distance back to score

print("no filter"); ask(news_db, "Will oil prices go up?")   # every topic
print("Business only"); ask(news_db, "Will oil prices go up?",   # the same question,
                            where={"topic": "Business"})   # business stories only

# the question's vector
q = model.encode("Will oil prices go up?", normalize_embeddings=True)
_, found = hnsw.search(q.reshape(1, -1), 10)       # the plain index's ten best
world = [i for i in found[0] if LABELS[i] == "World"]   # filter afterwards
print("filter after the search: ", len(world), "World stories left")   # what is left
# filter while searching
r = news_db.query(query_embeddings=[q], n_results=10, where={"topic": "World"})
# how many came back
print("filter inside the search:", len(r["ids"][0]), "World stories")

SHOP = [   # (text, section, who may see it)
    # prices
    ("Ginger chai costs 25 rupees and masala chai costs 20.", "Menu", "customer"),
    # an extra charge
    ("Oat milk costs 10 rupees extra in any chai.", "Diet", "customer"),
    ("Our poha is cooked with peanuts.", "Diet", "customer"),   # an allergy warning
    # holidays
    ("We are closed on Diwali and on the day after Holi.", "Hours", "customer"),
    # a discount
    ("Orders of more than 50 cups get 10 percent off.", "Orders", "customer"),
    # a staff rule
    ("Office flasks must be collected the same evening.", "Orders", "staff"),
    # a staff rule
    ("Use the clean pot on the left shelf for oat milk.", "Diet", "staff"),
    # a staff rule
    ("Milk must never stay out of the fridge for two hours.", "Safety", "staff")]

shop_client = chromadb.PersistentClient(path="shop_db")   # saved in a folder
shop = shop_client.get_or_create_collection(       # reopens it if it exists
    "handbook", configuration={"hnsw": {"space": "cosine"}})   # HNSW, cosine scores
shop.upsert(                                       # add, or replace if the id exists
    ids=[f"note{i}" for i in range(len(SHOP))],    # note0, note1, ...
    # vectors
    embeddings=model.encode([t for t, _, _ in SHOP], normalize_embeddings=True),
    documents=[t for t, _, _ in SHOP],             # the text
    metadatas=[{"section": s, "audience": a} for _, s, a in SHOP])   # section, audience
print(shop.count(), "notes saved")                 # how many are stored

print("no filter"); ask(shop, "Is there anything about oat milk?", k=3)   # every note
# the same question,
print("customers only"); ask(shop, "Is there anything about oat milk?", k=3,
                             where={"audience": "customer"})   # customer notes only

ask(shop, "How much will my chai cost?", k=3,      # a question about price
    where={"$and": [{"section": {"$in": ["Menu", "Diet"]}},   # either section
                    {"audience": "customer"}]})    # and meant for customers


# Picking and Running One

del shop, shop_client                              # forget everything in memory
again = chromadb.PersistentClient(path="shop_db")  # open the folder afresh
shop = again.get_collection("handbook")            # the collection is still there
print(shop.count(), "notes after reopening")       # still all there?
size = sum(os.path.getsize(os.path.join(d, f))     # bytes of every saved file
           for d, _, files in os.walk("shop_db") for f in files)   # in the folder
print(f"{size / 1e6:.1f} MB on disk")              # the folder's size

new = "Oat milk now costs 15 rupees extra in any chai."   # the price went up
shop.update(ids=["note1"], documents=[new],        # replace note1 in place
            # and a new vector
            embeddings=model.encode([new], normalize_embeddings=True))
shop.delete(ids=["note5"])                         # the flask rule is gone
print(shop.count(), "notes")                       # one fewer now
print(shop.get(ids=["note1"])["documents"])        # read one note back by its id
ask(shop, "How much extra is oat milk?", k=1)      # search for the new price


# Practice and Review


# What Comes Next
