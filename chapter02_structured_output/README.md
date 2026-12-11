# Chapter 2: Structured Output

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Building-LLM-Applications/blob/main/chapter02_structured_output/notebook.ipynb)

This folder holds the code for Chapter 2 of *Building LLM Applications*, the ninth book in the [ML Manuals](https://github.com/MLManuals) series.

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book, ready to open in Colab.
- `script.py` -- the same code as a plain Python script, in case you would rather run it from the command line.

**Choosing a model.** The notebook's first step asks whether you have an API key. With a key from Anthropic (Claude), OpenAI or Google Gemini, it reads the key from Colab Secrets or asks you to paste it, hidden. Without a key, it starts a free open model, Qwen2.5 1.5B Instruct, on your own computer with `transformers serve`, which needs no account (about 3 GB downloaded the first time; a GPU runtime makes it much faster).

Schemas (Section 2.2) are enforced by Anthropic, OpenAI and Gemini. Anthropic has no JSON mode, so the two JSON mode cells in Section 2.1 print an error with a Claude key (the book shows that error and says so), and Claude accepts only the default temperature of 1.0, so the temperature cell prints that error too. The free local server accepts the request but does not force the shape, so the validation and repair code in Sections 2.3 and 2.4 has more to catch.

Model answers vary from run to run and from model to model, so your output will not match the book word for word, but it will make the same points.
