# Shared data for the RAG projects (05–07, 09)

- [`corpus/`](corpus/): 8 help-centre pages of **Voltera Cycles, a made-up e-bike company**. It's made up on
  purpose: the model cannot know these facts from training, so a correct answer proves retrieval worked.
- [`questions.json`](questions.json): 22 test questions. Each one lists:
  - `expected_docs`: the file(s) that contain the answer (empty = the answer is **not** in the corpus).
  - `answer_contains`: the answer is correct if it contains **any** of these strings.

Questions q21 and q22 are deliberately unanswerable: a good RAG system says "I don't know" instead of
inventing a CEO or a price.
