# Chapter 5: Vector Databases

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Building-LLM-Applications/blob/main/chapter05_vector_databases/notebook.ipynb)

This folder holds the code for Chapter 5 of *Building LLM Applications*, the ninth book in the [ML Manuals](https://github.com/MLManuals) series.

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book, ready to open in Colab.
- `script.py` -- the same code as a plain Python script, in case you would rather run it from the command line.

This chapter needs no key and no language model. It downloads the AG News dataset and embeds 50,000 stories on your own computer, which takes a while on a CPU the first time; the vectors are saved to `news50k.npy` so later runs skip that step.

Model answers vary from run to run and from model to model, so your output will not match the book word for word, but it will make the same points.
