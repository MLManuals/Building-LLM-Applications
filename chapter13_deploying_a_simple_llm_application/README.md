# Chapter 13: Deploying a Simple LLM Application

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Building-LLM-Applications/blob/main/chapter13_deploying_a_simple_llm_application/notebook.ipynb)

This folder holds the code for Chapter 13 of *Building LLM Applications*, the ninth book in the [ML Manuals](https://github.com/MLManuals) series.

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book, ready to open in Colab.
- `script.py` -- the same code as a plain Python script, in case you would rather run it from the command line.
- `handbook.md` -- the chai shop's staff handbook that the chapter's app answers from.

**Choosing a model.** The notebook's first step asks whether you have an API key. With a key from Google Gemini (free, no card), OpenAI or Anthropic, it reads the key from Colab Secrets or asks you to paste it, hidden. Without a key, it starts a free open model, Qwen2.5 1.5B Instruct, on your own computer with `transformers serve`, which needs no account (about 3 GB downloaded the first time; a GPU runtime makes it much faster).

The notebook writes the whole app into a `chai_bot` folder, runs it as a real web server on port 8000 and sends it requests. (The free local model server, if you chose it, uses port 8090, so the two never clash.) To open the chat page in Colab, run `from google.colab.output import serve_kernel_port_as_window` and then `serve_kernel_port_as_window(8000)`.

Model answers vary from run to run and from model to model, so your output will not match the book word for word, but it will make the same points.
