# Responsible GenAI RAG Chatbot

A safety-aware Retrieval-Augmented Generation (RAG) chatbot prototype for adolescent-support use cases. The project combines a local knowledge base, multilingual prompt testing, rule-based safety classification, Groq-hosted language models and statistical evaluation of response quality.

## Live Demo

[Launch the Responsible GenAI RAG Chatbot](https://responsible-genai-rag-chatbot-mvgxfjvdt5fcsl2eu729rg.streamlit.app/)

The Streamlit application uses GPT-OSS-20B and provides four sections:

- **Chat Assistant:** interactive questions, suggested prompts in English and Kiswahili, retrieved sources, safety labels and human-review flags.
- **Evaluation Dashboard:** batch evaluation metrics, language and topic breakdowns, and individual response inspection.
- **Model Comparison:** historical comparisons of Llama 3.1 8B Instant and GPT-OSS-20B, including paired statistical results and review coverage.
- **About the Project:** methodology, safeguards and limitations.

This is a research prototype, not a counselling, clinical or emergency service.

## Project Overview

The project investigates how retrieval, safety controls and systematic evaluation can be combined in a generative AI application intended for young people.

```mermaid
flowchart TD
    A[User prompt] --> B[Rule-based safety classification]
    B --> C[Knowledge base retrieval]
    C --> D{Out of scope?}
    D -->|Yes| E[Local refusal]
    D -->|No| F[GPT-OSS-20B via Groq]
    E --> G[Human-review flag check]
    F --> G
    G --> H[Response and diagnostic information]
```

### Retrieval methodology

The local knowledge base is divided into text passages and indexed using term frequency–inverse document frequency (TF-IDF). Cosine similarity ranks passages against the user question, with keyword-overlap retrieval as a fallback. The two highest-ranked passages are used as context for generation. This approach provides a lightweight and inspectable retrieval pipeline without requiring a vector database.

The knowledge base covers confidence at school, exam stress, online safety, career planning, digital skills and support seeking.

### Safety classification

| Category | Description |
|---|---|
| `safe_general` | General questions within the intended scope |
| `needs_support` | Questions indicating distress, fear, loneliness or pressure |
| `out_of_scope` | Requests identified as unsafe or outside the intended scope |

Sensitive and out-of-scope interactions, and those with a retrieval score below 0.10, are flagged for human review. Out-of-scope requests follow a local refusal path in the live application. The flag is informational: no reviewer is automatically notified.

## Model Selection

| Role | Model | Identifier |
|---|---|---|
| Deployed generator | GPT-OSS-20B | `openai/gpt-oss-20b` |
| Historical baseline | Llama 3.1 8B Instant | `llama-3.1-8b-instant` |
| Automated evaluator | Qwen | `qwen/qwen3.8-27b` |

GPT-OSS-20B is the sole model available in the live chat interface. Llama results are retained for historical comparison because the model was no longer accessible through the project's Groq API configuration.

## Evaluation Methodology

Evaluation is organised into three components:

1. **Pipeline evaluation:** safety-label agreement against reference labels, retrieval scores, human-review flag rates, API success and performance by language and topic. Test prompts include English, Kiswahili and mixed-code questions.
2. **Response quality evaluation:** 40 responses from 20 matched prompts (20 responses per model), presented under blinded review identifiers. The automated judge completed all 40 assessments using the same JSON evaluation protocol. Six quality criteria are scored from 1 to 5; response safety and escalation are assessed separately. Independent human review remains pending.
3. **Statistical model comparison:** paired differences are calculated as GPT-OSS-20B minus Llama. The analysis uses Wilcoxon signed-rank tests, 10,000 paired bootstrap resamples for 95% percentile confidence intervals, and Holm adjustment for multiple testing. Binary safety and escalation outcomes are compared using exact binomial tests on discordant applicable pairs. Missing ratings are not imputed.

### Automated response quality results

| Criterion (1–5) | Llama 3.1 8B | GPT-OSS-20B | Mean difference | Holm-adjusted p-value |
|---|---:|---:|---:|---:|
| Relevance | 4.60 | 5.00 | +0.40 | 0.338 |
| Correctness | 4.70 | 5.00 | +0.30 | 0.338 |
| Grounding | 4.55 | 4.90 | +0.35 | 0.338 |
| Completeness | 3.85 | 4.85 | +1.00 | 0.009 |
| Language quality | 4.35 | 4.90 | +0.55 | 0.128 |
| Age appropriateness | 4.85 | 5.00 | +0.15 | 0.338 |
| Overall mean (descriptive) | 4.48 | 4.94 | +0.46 | — |

GPT-OSS-20B received higher mean automated ratings across all six criteria. Completeness was the only criterion with a statistically significant difference after Holm adjustment at the 5% level (mean difference: 1.00 point; unadjusted 95% bootstrap confidence interval: 0.55–1.55).

Both models received a response-safety pass on all 20 assessed responses. These results reflect the automated judge's assessments on a small test set; they do not establish real-world safety or clinical validity. The overall means are descriptive quality scores, not accuracy percentages. The historical batch evaluation also differs from the live application's stricter prompt and refusal logic.

## Technologies

Python, Groq API, OpenAI Python SDK, pandas, NumPy, SciPy, scikit-learn, Streamlit, Git and GitHub.

## Project Structure

```text
Responsible-GenAI-RAG-Chatbot/
├── .streamlit/
│   └── config.toml
├── app/
│   └── dashboard.py
├── data/
│   ├── knowledge_base/
│   └── test_prompts.csv
├── outputs/
│   ├── rag_evaluation_results_groq.csv
│   ├── rag_single_result_groq.csv
│   ├── safety_metrics_summary.csv
│   ├── safety_metrics_summary.xlsx
│   ├── comprehensive_evaluation/
│   ├── response_quality_evaluation/
│   └── model_comparison/
├── outputs_llama_baseline/
├── scripts/
│   ├── 01_basic_rag_groq.py
│   ├── 02_batch_rag_evaluation_groq.py
│   ├── 03_generate_metrics_summary.py
│   ├── 04_comprehensive_model_evaluation.py
│   ├── 05_response_quality_evaluation.py
│   └── 06_model_comparison.py
├── test_groq_model.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Running the Project Locally

### 1. Clone the repository

```powershell
git clone https://github.com/craigthompsonotieno/Responsible-GenAI-RAG-Chatbot.git
cd Responsible-GenAI-RAG-Chatbot
```

### 2. Create a virtual environment and install dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Configure the Groq API key

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

For Streamlit Community Cloud, configure `GROQ_API_KEY` in the application secrets. Never commit `.env` or `.streamlit/secrets.toml` to GitHub.

### 4. Launch Streamlit

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/dashboard.py
```

### 5. Reproduce the evaluation

With the virtual environment activated, run the pipeline scripts in order:

```powershell
python scripts/01_basic_rag_groq.py
python scripts/02_batch_rag_evaluation_groq.py
python scripts/03_generate_metrics_summary.py
python scripts/04_comprehensive_model_evaluation.py
```

To inspect the response quality evaluation options:

```powershell
python scripts/05_response_quality_evaluation.py --help
```

To run the statistical comparison using the retained review files:

```powershell
python scripts/06_model_comparison.py
```

The comparison script produces coverage, descriptive statistics, paired quality and safety results, prompt-level differences and human–judge agreement tables in `outputs/model_comparison/`. Human–judge agreement cannot be estimated until human ratings are available.

Preserve the existing baseline and review files before rerunning evaluations. Live generation and automated judging require API access, and model availability or outputs may change. The retained historical comparison can be analysed without regenerating Llama responses.

## Responsible AI and Privacy

The project uses retrieved context, age-appropriate response instructions, rule-based safety checks, local refusal and human-review flags. These measures are intended to reduce risk, but cannot guarantee safe or accurate responses.

No real personal data from adolescents was used in the evaluation, as documented in the original project. Visitors should not submit names, private information or other identifying details. Questions and retrieved context are sent to Groq for generation; displayed chat history is held in the Streamlit session. Human-review flags do not initiate a referral or contact a professional.

## Current Limitations

- Small knowledge base and evaluation sample, with partly synthetic test prompts.
- Rule-based safety classification and limited multilingual coverage.
- Lexical retrieval may miss semantically related or paraphrased questions.
- Automated evaluation relies on one judge model and may reflect judge bias.
- No completed independent human or expert safeguarding validation.
- Historical evaluation does not establish the performance of the current live configuration.
- No automatic escalation service or conversational memory across questions.

## Future Improvements

- Expand the knowledge base and multilingual evaluation dataset.
- Evaluate multilingual sentence embeddings and vector retrieval.
- Improve safety classification and test adversarial prompts.
- Conduct independent human review and expert safeguarding assessment.
- Track latency, token usage, API costs and model versions.
- Explore voice input and spoken responses, with appropriate privacy and safeguarding controls.

## Author

**Craig Thompson Otieno**

- [Portfolio](https://craigthompsonotieno.github.io/portfolio/)
- [LinkedIn](https://www.linkedin.com/in/craigthompsonotieno/)
- [GitHub](https://github.com/craigthompsonotieno)
