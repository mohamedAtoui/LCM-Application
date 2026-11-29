# LCM Application

A small **large concept model** prototype: predict the next vector in a sequence
of sentence embeddings. The current implementation covers causal vector prediction
and training. Sentence encoding, text decoding and semantic evaluation remain open.

## Run the prototype

Use Python 3.11 or 3.12.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest
python concept_model.py
python -m pytest -q
```

The default is a local smoke experiment on synthetic unit-circle vectors, not
sentence embeddings. It checks that the model trains and that causal masking works.
A report and reloadable checkpoint go to `outputs/smoke/`.

To supply real embeddings, save a finite NumPy array shaped `(sentences, dimensions)`
in sequence order, then run:

```sh
python concept_model.py --embeddings embeddings.npy --output outputs/embeddings
```

The first 80% trains the model and its scaler; the last 20% evaluates one-step
prediction against the previous-vector baseline. Preserve your encoder revision,
text provenance and sequence boundaries when interpreting an embedding run.

[`concept_model.py`](concept_model.py) is the complete implementation.
[The recorded smoke report](examples/smoke/report.json) is only a software check.
This prototype does not reproduce Meta's LCM training, implement SONAR, or turn
predicted vectors into text. Those require a defined text application and suitable
encoder/decoder models before semantic claims can be evaluated.
