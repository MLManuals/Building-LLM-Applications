# Chapter 10: Designing an LLM Application's Architecture

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Building-LLM-Applications/blob/main/chapter10_designing_an_llm_applications_architecture/notebook.ipynb)

This folder holds the code for Chapter 10 of *Building LLM Applications*, the ninth book in the [ML Manuals](https://github.com/MLManuals) series.

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book, ready to open in Colab.
- `script.py` -- the same code as a plain Python script, in case you would rather run it from the command line.
- `handbook.md` -- the chai shop's staff handbook that the chapter's app answers from.

**Choosing a model.** The notebook's first step asks whether you have an API key. With a key from Anthropic (Claude), OpenAI or Google Gemini, it reads the key from Colab Secrets or asks you to paste it, hidden. Without a key, it starts a free open model, Qwen2.5 1.5B Instruct, on your own computer with `transformers serve`, which needs no account (about 3 GB downloaded the first time; a GPU runtime makes it much faster).

This chapter compares a small and a larger model. With Claude those are Claude Haiku and Claude Sonnet (Gemini 3.1 Flash Lite and 3.5 Flash, or GPT-4.1 nano and mini, also work); with the free local server they are Qwen2.5 1.5B and 3B Instruct.

Model answers vary from run to run and from model to model, so your output will not match the book word for word, but it will make the same points.
