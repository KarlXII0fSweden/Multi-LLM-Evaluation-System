# Multi-LLM Evaluation and Prompt Engineering System

**Author:** Azar Salaam  
**Academic project:** Design and Development of Generative AI Applications — University of North Carolina at Charlotte

An object-oriented Python command-line application that compares answers to programming questions from four large language models using the Groq API. A separate evaluator model selects the strongest candidate response and explains its decision.

## Features

- Three selectable prompt strategies: zero-shot, few-shot, and chain-of-thought-style prompting.
- Four configurable candidate models from the GPT-OSS and Qwen families.
- A fifth model acts as an LLM-as-a-Judge, assessing correctness, clarity, best practices, relevance, and practical usefulness.
- Model-specific reasoning settings, reusable API client, and error handling.
- Interactive terminal menu for repeated questions and switching prompt strategies.

## Architecture

```mermaid
flowchart TD
    A[User Python question] --> B[Select prompt strategy]
    B --> C[PythonHelpBot]
    C --> D[GroqClient: candidate model A]
    C --> E[GroqClient: candidate model B]
    C --> F[GroqClient: candidate model C]
    C --> G[GroqClient: candidate model D]
    D --> H[Evaluator model]
    E --> H
    F --> H
    G --> H
    H --> I[Winning response and explanation]
```

The implementation queries the candidate models sequentially, then forwards their answers and the original question to the evaluator. The diagram shows logical dependencies rather than parallel execution.

| Component | Responsibility |
| --- | --- |
| `GroqClient` | Authenticates with Groq, sets model-specific generation arguments, and handles API errors. |
| `PythonHelpBot` | Manages the terminal interface, prompt templates, multi-model queries, and response evaluation. |

## Getting started

### Prerequisites

- Python 3.13 recommended (the assistant is configured to answer Python 3.13 questions).
- A Groq API account and API key.
- Internet access and access to the model IDs configured in `main.py`.

Clone or download this repository, open a terminal in its root, and install the dependencies in a virtual environment.

**Windows (PowerShell):**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Set GROQ_API_KEY in .env before running:
python main.py
```

**macOS/Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
# Set GROQ_API_KEY in .env before running:
python main.py
```

Before running the program, edit your local `.env` file to set `GROQ_API_KEY`. Never commit this file or share your key. Model IDs and supported reasoning arguments can change; review the constants and `reasoning_settings_for` in `main.py` if the API rejects a configured model or parameter. API usage may incur charges depending on your Groq account.

## Example workflow

1. Choose a prompting technique.
2. Enter a question, such as "Why does my list index cause an IndexError?"
3. Review the answers from the four candidate models.
4. Review the evaluator's winning answer, justification, and identified strengths.
5. Ask a new question or change the prompting technique.

## Limitations and future work

The evaluator's judgment is an LLM-generated assessment rather than independently verified accuracy. Each round makes separate API requests and does not retain conversation history. Potential extensions include execution-based checks of generated code, repeatable benchmarks, structured evaluation output, parallel candidate requests, and tests using a mocked API client.

The source file is preserved from the original academic project; the README and setup files were added for portfolio presentation.

