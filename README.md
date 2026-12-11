# Building LLM Applications -- Code Companion

This repository holds the code for every chapter of *Building LLM Applications*, the ninth book in the [ML Manuals](https://github.com/MLManuals) series: how to turn a language model into a real application, by calling it reliably, getting structured answers, giving it your own documents with retrieval, giving it tools, memory and a sensible architecture, then testing it, protecting it and putting it on the web, every idea explained in plain English before a line of code.

Each chapter gets its own folder with a runnable Jupyter notebook and an equivalent plain Python script, so you can follow along in Colab, in Jupyter, or from the command line.

## Chapters

| # | Chapter | Open in Colab |
|---|---|---|
| 1 | [From Model to Application](chapter01_from_model_to_application/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Building-LLM-Applications/blob/main/chapter01_from_model_to_application/notebook.ipynb) |
| 2 | [Structured Output](chapter02_structured_output/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Building-LLM-Applications/blob/main/chapter02_structured_output/notebook.ipynb) |
| 3 | [Embeddings for Retrieval](chapter03_embeddings_for_retrieval/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Building-LLM-Applications/blob/main/chapter03_embeddings_for_retrieval/notebook.ipynb) |
| 4 | [Chunking Documents](chapter04_chunking_documents/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Building-LLM-Applications/blob/main/chapter04_chunking_documents/notebook.ipynb) |
| 5 | [Vector Databases](chapter05_vector_databases/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Building-LLM-Applications/blob/main/chapter05_vector_databases/notebook.ipynb) |
| 6 | [Retrieval Augmented Generation](chapter06_retrieval_augmented_generation/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Building-LLM-Applications/blob/main/chapter06_retrieval_augmented_generation/notebook.ipynb) |
| 7 | [Tool Calling Basics](chapter07_tool_calling_basics/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Building-LLM-Applications/blob/main/chapter07_tool_calling_basics/notebook.ipynb) |
| 8 | [Building Real Tools](chapter08_building_real_tools/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Building-LLM-Applications/blob/main/chapter08_building_real_tools/notebook.ipynb) |
| 9 | [Giving Chatbots Memory](chapter09_giving_chatbots_memory/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Building-LLM-Applications/blob/main/chapter09_giving_chatbots_memory/notebook.ipynb) |
| 10 | [Designing an LLM Application's Architecture](chapter10_designing_an_llm_applications_architecture/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Building-LLM-Applications/blob/main/chapter10_designing_an_llm_applications_architecture/notebook.ipynb) |
| 11 | [Evaluating RAG and LLM Apps](chapter11_evaluating_rag_and_llm_apps/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Building-LLM-Applications/blob/main/chapter11_evaluating_rag_and_llm_apps/notebook.ipynb) |
| 12 | [Safety and Reliability in Production](chapter12_safety_and_reliability_in_production/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Building-LLM-Applications/blob/main/chapter12_safety_and_reliability_in_production/notebook.ipynb) |
| 13 | [Deploying a Simple LLM Application](chapter13_deploying_a_simple_llm_application/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Building-LLM-Applications/blob/main/chapter13_deploying_a_simple_llm_application/notebook.ipynb) |

## What's in each folder

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book. Open the Colab badge above and run the cells from the top.
- `script.py` -- the same code as a plain Python script, in case you would rather run it from the command line.
- `README.md` -- what the chapter needs and anything that behaves differently from the book.
- `handbook.md` -- in the chapters whose app answers from the chai shop's staff handbook.

## Choosing a model: your own key, or none at all

Every chapter that talks to a language model starts with a short **Step 0** cell that asks one question: *Do you have an API key for Gemini, OpenAI or Anthropic?*

- **Yes.** Name the company, and the notebook reads your key from Colab Secrets (`GEMINI_API_KEY`, `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`), or asks you to paste it if it is not there. The key is never printed or saved. Google Gemini has a free tier that needs no payment card, which is what the book uses: create a key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey). OpenAI keys are at [platform.openai.com/api-keys](https://platform.openai.com/api-keys) and Anthropic keys at [platform.claude.com/settings/keys](https://platform.claude.com/settings/keys).
- **No.** The notebook starts a free open model, Qwen2.5 1.5B Instruct, on your own computer with `transformers serve`, and talks to it through the same `openai` library. It needs no account and no key. It downloads about 3 GB the first time, answers more slowly on a CPU (in Colab, choose a T4 GPU under Runtime, Change runtime type) and is less capable than the hosted models, so its answers will differ more from the book's.

Whichever you choose, every line of the book's code stays the same. The only change from the book is in each chapter's setup cell, which reads the address, key and model name chosen in Step 0 instead of a Gemini key from Secrets.

**Never put a key in a notebook, a script or a commit.** Keep it in Colab Secrets or an environment variable, as Chapter 1 explains.

## Running locally instead of Colab

```
git clone https://github.com/MLManuals/Building-LLM-Applications.git
cd Building-LLM-Applications
pip install -r requirements.txt
jupyter notebook
```

Outside Colab, Step 0 asks you to paste your key (hidden as you type), or starts the local model if you have none.

## The data

Nothing needs an account except the hosted model you choose. The embedding models (`all-MiniLM-L6-v2` and a small reranker) run on your own computer through `sentence-transformers`. Chapter 4 writes the chai shop's handbook, and the later chapters that need it download it from this repository. Chapter 5 downloads the public AG News dataset. Chapters 7 and 8 call Open Meteo, a free weather service with no key.

Every chapter is self contained, so every notebook here runs on its own from top to bottom.

Language models answer a little differently every time, and different models write in different ways, so treat the outputs printed in the book as what you should land close to, not as exact text.

## About the book

*Building LLM Applications* assumes only basic Python. It starts with a single call to a hosted model and builds, chapter by chapter, a complete assistant for a small chai shop: structured output, embeddings, chunking, vector databases and retrieval augmented generation; tool calling and real tools; memory and application architecture; evaluation, safety and reliability; and finally deployment as a web API. It is the ninth book in the ML Manuals series.
