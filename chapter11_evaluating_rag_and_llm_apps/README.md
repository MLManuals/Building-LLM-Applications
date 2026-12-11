# Chapter 11: Evaluating RAG and LLM Apps

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Building-LLM-Applications/blob/main/chapter11_evaluating_rag_and_llm_apps/notebook.ipynb)

This folder holds the code for Chapter 11 of *Building LLM Applications*, the ninth book in the [ML Manuals](https://github.com/MLManuals) series.

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book, ready to open in Colab.
- `script.py` -- the same code as a plain Python script, in case you would rather run it from the command line.
- `handbook.md` -- the chai shop's staff handbook that the chapter's app answers from.

**Choosing a model.** The notebook's first step asks whether you have an API key. With a key from Google Gemini (free, no card), OpenAI or Anthropic, it reads the key from Colab Secrets or asks you to paste it, hidden. Without a key, it starts a free open model, Qwen2.5 1.5B Instruct, on your own computer with `transformers serve`, which needs no account (about 3 GB downloaded the first time; a GPU runtime makes it much faster).

The evaluation runs about eighty model calls, so on a free tier it can take several minutes. The saved runs `baseline.json` and `cheaper.json` are written to the working folder.

Model answers vary from run to run and from model to model, so your output will not match the book word for word, but it will make the same points.
