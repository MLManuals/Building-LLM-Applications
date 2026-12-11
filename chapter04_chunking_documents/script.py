"""Chapter 4: Chunking Documents -- code from the book, run top to bottom."""


# Why Chunk Size Matters

# %%writefile handbook.md
open("handbook.md", "w").write(r"""# Maya's Chai Corner: Staff Handbook

## Our Story

Maya's Chai Corner began in 2019 as a single stove on a busy street corner, where
Maya sold chai to bus drivers and students before sunrise. Within a year she had
rented the small shop next door and added muffins made from her grandmother's
recipe. Today the shop serves more than three hundred cups on a busy day. Every new
helper spends the first day watching Leo at the counter before serving anyone
alone.

## The Menu

Every chai is brewed fresh in small pots, never kept warm in a flask. Masala chai is
brewed with black tea, milk, sugar, ginger, cardamom and cloves. Ginger chai uses
fresh ginger root and is the favourite on cold mornings. Customers can ask for less
sugar or no sugar at no extra charge.

| Item | Price in coins |
| Masala chai | 20 |
| Ginger chai | 25 |
| Cardamom chai | 25 |
| Muffin | 15 |
| Toast | 30 |
| Granola | 40 |
""")

# %%writefile -a handbook.md
open("handbook.md", "a").write(r"""
## Allergies and Diet

Many customers avoid milk, so we keep oat milk in the small fridge. Any chai can be
made with it. It costs 10 coins extra, and the helper must use the clean pot kept
on the left shelf. The muffin batter is made from wheat flour, so it contains
gluten. Our granola is a breakfast of toasted oats. It is cooked with peanuts and
honey, so warn anyone who mentions a nut allergy. Toast uses salted
butter.

## Opening Hours

The shop opens at 7 am and closes at 9 pm every day, including Sundays. We are
closed on New Year's Day and on 1 May, and Maya puts a notice on the door a
week before. During heavy rain the shop may open an hour late, because the milk
delivery comes later.
""")

# %%writefile -a handbook.md
open("handbook.md", "a").write(r"""
## Paying

We accept cash, cards and contactless payments at the counter. We do not accept cheques.
Regular customers may keep a monthly account, but only after Maya has agreed to it,
and accounts are settled on the first Sunday of every month.

## Office and Large Orders

Orders of more than 20 cups for offices must be placed a day in advance. We deliver
large orders ourselves, but only within 2 km of the shop. Orders of more than 50
cups get 10 percent off the whole bill. Flasks and paper cups are included, and the
flasks must be collected the same evening.
""")

# %%writefile -a handbook.md
open("handbook.md", "a").write(r"""
## Seating and Space

There are only twelve seats, so large groups usually take their order away. There is
no wifi in the shop, but there are two charging points beside the window seats. Dogs
are welcome on the bench outside but not inside the shop.

## Food Safety and Leftovers

Milk must never stay out of the fridge for more than two hours. Muffins are baked
fresh every morning and are never sold the next day. Muffins left at closing time
are given to the night shelter nearby. The counter is wiped down every hour and
after every spill.

## Rainy Days

On rainy days we give a free ginger biscuit with every hot chai. Keep the mats by
the door dry, and put the umbrella stand outside when the first customer arrives.
""")

from sentence_transformers import SentenceTransformer   # embedding models
from sentence_transformers.util import cos_sim     # cosine similarity

model = SentenceTransformer("all-MiniLM-L6-v2")    # small, free, runs locally
HANDBOOK = open("handbook.md").read()              # the whole file as one string
print(len(HANDBOOK.split()), "words")              # split() cuts at every space
tokens = model.tokenizer.tokenize(HANDBOOK)        # the word pieces the model sees
# tokens against the limit
print(len(tokens), "tokens, but the model reads only", model.max_seq_length)

def fixed_chunks(text, size, overlap=0):           # cut every `size` words
    words = text.split()                           # the text as a list of words
    step = size - overlap                          # how far each new chunk moves on
    chunks = []                                    # the pieces cut so far
    for start in range(0, len(words), step):       # the first word of each piece
        chunks.append(" ".join(words[start:start + size]))   # glue words back
        if start + size >= len(words):             # this piece reached the end
            break                                  # so stop cutting
    return chunks                                  # every piece, in order

chunks = fixed_chunks(HANDBOOK, 10)                # pieces of 10 words
print(len(chunks), "chunks")                       # how many pieces
for chunk in chunks[2:5]:                          # three pieces from the start
    print(chunk)                                   # one piece per line

# fourteen questions, each with the exact words of its answer in the handbook
QUESTIONS = [
    ("How much extra does oat milk cost?", "10 coins extra"),   # price
    ("Does the granola have nuts in it?", "cooked with peanuts"),   # allergy
    ("Are you open on New Year's Day?", "closed on New Year's Day"),   # hours
    ("Can I pay by cheque?", "do not accept cheques"),   # paying
    ("Is there a discount for a really big office order?", "10 percent off"),   # orders
    ("How far away will you deliver?", "within 2 km"),   # delivery
    ("What do you do with muffins you don't sell?", "night shelter"),   # leftovers
    ("How long can milk be left out?", "more than two hours"),   # safety
    ("How much is a ginger chai?", "Ginger chai | 25"),   # the table
    ("Can I charge my phone?", "two charging points"),   # seating
    ("Can I bring my dog?", "Dogs are welcome"),   # dogs
    ("Is anything free when it rains?", "free ginger biscuit"),   # rain
    ("What does a new helper do on the first day?", "watching Leo"),   # staff
    ("How do I settle a monthly account?", "first Sunday of every month")]   # accounts

def search(question, chunks, vectors, budget=100): # best chunks within a budget
    scores = cos_sim(model.encode(question), vectors)[0]   # a score per chunk
    picked, used = [], 0                           # chosen chunks, words so far
    for i in scores.argsort(descending=True).tolist():     # best chunk first
        size = len(chunks[i].split())              # words in this chunk
        if picked and used + size > budget:        # it would overflow the budget
            break                                  # so stop here
        picked.append(i)                           # take this chunk
        used += size                               # and count its words
    return picked                                  # positions of the chosen chunks

def test(chunks, budget=100):                      # how many questions succeed
    vectors = model.encode(chunks)                 # embed every chunk once
    found = 0                                      # questions answered so far
    for question, answer in QUESTIONS:             # every question in turn
        picked = search(question, chunks, vectors, budget)   # the chosen chunks
        text = " ".join(" ".join(chunks[i].split()) for i in picked)  # one line
        found += answer in text                    # True counts as 1
    return found                                   # how many were answered

for size in [5, 10, 20, 30, 50, 75, 100]:          # chunk sizes in words
    chunks = fixed_chunks(HANDBOOK, size)          # cut the handbook
    # one line per size
    print(f"{size:3d} words  {len(chunks):3d} chunks  {test(chunks):2d} of 14 found")

import textwrap                                    # for printing long text neatly

for size in [10, 100]:                             # a tiny size and a big one
    chunks = fixed_chunks(HANDBOOK, size)          # cut the handbook
    for chunk in chunks:                           # look through every piece
        if "10 coins extra" in chunk:             # the oat milk price
            print(f"{size} words:")                # show the piece that holds it
            print(textwrap.fill(chunk, 80), "\n")  # wrapped at 80 letters


# Fixed, Recursive and Semantic Chunking

def ends_cleanly(chunk):                           # does it end at a clean place?
    last = chunk.strip().split("\n")[-1]           # its final line
    # a heading, or the end of a sentence or of a table row
    return last.startswith("#") or last.endswith((".", "?", "!", "|"))

chunks = fixed_chunks(HANDBOOK, 30)                # pieces of 30 words
cut = sum(not ends_cleanly(c) for c in chunks)     # pieces that stop mid sentence
print(cut, "of", len(chunks), "chunks stop in the middle of a sentence")   # the count

SEPARATORS = ["\n\n", ". ", " "]                   # paragraphs, sentences, words

def split_at(text, sep):                           # cut text at one separator
    if sep == ". ":                                # below the paragraph level
        text = " ".join(text.split())              # put the text on one line
    parts = text.split(sep)                        # cut at every separator
    if sep == ". ":                                # sentences lost their full stop
        parts = [p + "." for p in parts[:-1]] + parts[-1:]   # so put it back
    return [p.strip() for p in parts if p.strip()] # drop empty pieces

# cut at the coarsest separator that works
def recursive_chunks(text, max_words=30, seps=SEPARATORS):
    if len(text.split()) <= max_words:             # small enough already
        return [text.strip()]                      # so keep it whole
    sep, finer = seps[0], seps[1:]                 # try the coarsest cut first
    glue = " " if sep == ". " else sep             # how pieces are joined again
    chunks, current = [], ""                       # finished chunks, one growing
    for piece in split_at(text, sep):              # each paragraph or sentence
        joined = current + glue + piece if current else piece   # grow by one
        if len(joined.split()) <= max_words:       # it still fits
            current = joined                       # so keep growing
            continue                               # and move to the next piece
        if current:                                # the growing chunk is full
            chunks.append(current)                 # so close it
        if len(piece.split()) > max_words:         # the piece alone is too big
            chunks += recursive_chunks(piece, max_words, finer)  # cut it finer
            current = ""                           # and start afresh
        else:
            current = piece                        # start a new chunk with it
    if current:                                    # whatever is left at the end
        chunks.append(current)                     # close the last chunk
    return chunks                                  # every chunk, in order

chunks = recursive_chunks(HANDBOOK, 30)            # at most 30 words each
cut = sum(not ends_cleanly(c) for c in chunks)     # pieces that stop mid sentence
print(len(chunks), "chunks,", cut, "stop in the middle of a sentence")   # the count
for chunk in chunks[10:13]:                        # three pieces in a row
    print(textwrap.fill(" ".join(chunk.split()), 80), "\n")  # wrapped neatly

import re                                          # for finding sentence ends

def sentences(text):                               # the text as a list of sentences
    result = []                                    # the sentences found so far
    for block in text.split("\n\n"):               # every paragraph or table
        if block.startswith(("#", "|")):           # headings and tables
            result.append(block.strip())           # stay whole
            continue                               # and move to the next block
        flat = " ".join(block.split())             # the paragraph on one line
        result += re.split(r"(?<=[.?!]) ", flat)   # cut after . ? or !
    return result                                  # every sentence, in order

SENTS = sentences(HANDBOOK)                        # every sentence in order
SVECS = model.encode(SENTS)                        # one vector per sentence
# how alike each sentence is to the one after it
NEXT = [cos_sim(SVECS[i], SVECS[i + 1]).item() for i in range(len(SENTS) - 1)]
print(len(SENTS), "sentences")                     # how many there are
for i in range(12, 17):                            # five neighbours in a row
    # score, then the pair
    print(f"{NEXT[i]:.2f}  {SENTS[i][:36]}  ->  {SENTS[i + 1][:36]}")

def semantic_chunks(max_words=30, threshold=0.3):  # cut where the topic changes
    chunks = [SENTS[0]]                            # start with the first sentence
    for i in range(1, len(SENTS)):                 # every following sentence
        too_big = len((chunks[-1] + " " + SENTS[i]).split()) > max_words   # no room left?
        if NEXT[i - 1] < threshold or too_big:     # a new topic, or no room
            chunks.append(SENTS[i])                # start a new chunk
        else:
            chunks[-1] += " " + SENTS[i]           # same topic: keep adding
    return chunks                                  # every chunk, in order

print(len(semantic_chunks()), "chunks")            # how many pieces it made

print("max words   fixed  recursive  semantic")    # the heading
for size in [20, 30, 40, 50]:                      # the largest chunk allowed
    f = test(fixed_chunks(HANDBOOK, size))         # each method on the same test
    r = test(recursive_chunks(HANDBOOK, size))     # recursive
    s = test(semantic_chunks(size))                # semantic
    print(f"{size:9d} {f:7d} {r:10d} {s:9d}")      # one row of the table


# Overlap and Context Loss

for overlap in [0, 5, 10, 15]:                     # words shared with the last piece
    chunks = fixed_chunks(HANDBOOK, 30, overlap)   # 30 words, with this overlap
    # count and score
    print(f"overlap {overlap:2d}: {len(chunks)} chunks  {test(chunks)} of 14 found")

for overlap in [0, 5]:                             # without and with overlap
    print("overlap", overlap)                      # which setting this is
    for chunk in fixed_chunks(HANDBOOK, 30, overlap):   # every piece
        where = chunk.find("cheques")              # the rule about cheques
        if where >= 0:                             # this piece holds the word
            print("  ...", chunk[max(0, where - 30):where + 8])   # text before it

def top3(question, chunks):                        # the three best chunks
    vectors = model.encode(chunks)                 # embed every chunk
    scores = cos_sim(model.encode(question), vectors)[0]   # a score per chunk
    for i in scores.argsort(descending=True)[:3].tolist():   # the three highest scores
        text = " ".join(chunks[i].split())         # the chunk on one line
        # score and text
        print(textwrap.fill(f"{scores[i]:.2f} {text}", 80, subsequent_indent="     "))

top3("How much extra does oat milk cost?", SENTS)  # one sentence per chunk

# paragraph chunks
top3("How much extra does oat milk cost?", recursive_chunks(HANDBOOK, 50))


# Chunking Real Documents

chunks = recursive_chunks(HANDBOOK, 30)            # the recursive pieces again
alone = [c for c in chunks if c.startswith("## ")] # pieces that are only a heading
# the empty ones
print(len(alone), "chunks are a heading and nothing else, such as", repr(alone[1]))
for chunk in [c for c in chunks if "|" in c]:     # pieces holding table rows
    print(textwrap.fill(chunk, 80))                # show the whole piece

def pack(sents, max_words):                        # group sentences into chunks
    groups = [""]                                  # the groups made so far
    for s in sents:                                # every sentence in turn
        # no room left
        if groups[-1] and len((groups[-1] + " " + s).split()) > max_words:
            groups.append(s)                       # no room: start a new group
        else:
            groups[-1] = (groups[-1] + " " + s).strip()   # room: add it
    return groups                                  # every group, in order

def document_chunks(text, max_words=50):           # chunks that follow headings
    chunks, section = [], ""                       # the results, current heading
    for block in text.split("\n\n"):               # every paragraph or table
        block = block.strip()                      # drop stray line breaks
        if block.startswith("# "):                 # the document title
            continue                               # carries no facts
        if block.startswith("## "):                # a section heading
            section = block[3:]                    # remember it for what follows
            continue                               # and move to the next block
        if block.startswith("|"):                  # a table
            pieces = [block]                       # always kept whole
        else:                                      # a paragraph
            pieces = pack(sentences(block), max_words)   # whole sentences
        for piece in pieces:                       # each piece becomes a chunk
            chunks.append({"text": piece, "section": section,   # the text and its heading
                           "position": len(chunks)})     # where it came from
    return chunks                                  # every chunk, with its labels

DOC = document_chunks(HANDBOOK)                    # the handbook, by its structure
print(len(DOC), "chunks")                          # how many there are
for c in DOC[4:7]:                                 # three chunks with their labels
    # its labels and text
    print(c["position"], c["section"], "|", " ".join(c["text"].split())[:60])

def top1(chunks):                                  # right chunk ranked first
    vectors = model.encode(chunks)                 # embed every chunk once
    right = 0                                      # questions answered by rank 1
    for question, answer in QUESTIONS:             # every question in turn
        # the top chunk
        best = cos_sim(model.encode(question), vectors)[0].argmax().item()
        right += answer in " ".join(chunks[best].split())   # does it hold the answer?
    return right                                   # how many were right

texts = [c["text"] for c in DOC]                   # just the words
labelled = [c["section"] + ": " + c["text"] for c in DOC]   # heading in front
for name, chunks in [("fixed 50", fixed_chunks(HANDBOOK, 50)),   # every chunker
                     ("recursive 50", recursive_chunks(HANDBOOK, 50)),   # at a limit
                     ("semantic 50", semantic_chunks(50)),   # of 50 words
                     # and both document chunkers
                     ("document", texts), ("document labelled", labelled)]:
    # both scores
    print(f"{name:18s} {len(chunks):3d} chunks  {test(chunks):2d} of 14 in budget  "
          f"{top1(chunks):2d} of 14 first")


# Practice and Review


# What Comes Next
