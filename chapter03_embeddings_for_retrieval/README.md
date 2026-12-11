# Chapter 3: Embeddings for Retrieval

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Building-LLM-Applications/blob/main/chapter03_embeddings_for_retrieval/notebook.ipynb)

This folder holds the code for Chapter 3 of *Building LLM Applications*, the ninth book in the [ML Manuals](https://github.com/MLManuals) series.

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book, ready to open in Colab.
- `script.py` -- the same code as a plain Python script, in case you would rather run it from the command line.

**Choosing a model.** The notebook's first step asks whether you have an API key. With a key from Google Gemini (free, no card), OpenAI or Anthropic, it reads the key from Colab Secrets or asks you to paste it, hidden. Without a key, it starts a free open model, Qwen2.5 1.5B Instruct, on your own computer with `transformers serve`, which needs no account (about 3 GB downloaded the first time; a GPU runtime makes it much faster).

The embedding models run on your own computer through `sentence-transformers`, so most of the chapter needs no key at all. The one cell that compares a hosted embedding model needs a Gemini key and skips itself otherwise.

Model answers vary from run to run and from model to model, so your output will not match the book word for word, but it will make the same points.
