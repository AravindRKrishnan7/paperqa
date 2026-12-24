# paperqa

Turns a question paper (photo, scan or PDF) into answers taken from your own documents.
Everything runs on your machine.

    photo / scan --> Tesseract --\
    digital PDF  --> Poppler   ---+--> find questions --> search documents --> Qwen (Ollama) --> checks --> .md + .json

## Setup (Mac)

    brew install tesseract tesseract-lang poppler ollama
    brew services start ollama
    ollama pull qwen3.5:9b
    ollama pull qwen3-embedding:0.6b
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

On a low-memory machine use the smaller model: `ollama pull qwen3.5:4b`, then add `--model qwen3.5:4b`.

## Use

Options such as `--model` and `--lang` go before the command.

    python -m paperqa check                      # are all tools and models ready?
    python -m paperqa selftest                   # sample papers through the real model, compared with known answers
    python -m paperqa index my_documents/        # pdf, docx, txt, md, images; rerun after adding files
    python -m paperqa read paper.jpg             # see the extracted text and questions only
    python -m paperqa answer paper.jpg           # writes output/paper_answers.md and .json

Malayalam: use `--lang eng+mal` for both `index` and `answer`.

## Status of each answer

| Status | Meaning |
|---|---|
| answered | The cited passages passed the automatic checks |
| review | Something looks unsupported, such as a number that is not in the source. Read it |
| not_found | The documents do not contain the answer |
| error | The model or Ollama failed for this question |

The checks catch invented numbers, missing sources and unrelated wording. They cannot catch every wrong
answer: a real fact about the wrong thing can still pass, so a person should read the answers.

## Limits

- Handwriting, equations, diagrams and two-column papers are not handled reliably.
- Very blurred photos give a low-confidence warning. Retake the photo.

## Tests

    pip install pytest && python -m pytest tests

These use a stand-in for Ollama with fixed replies, so they cover everything except Qwen itself.
`selftest` covers Qwen.
