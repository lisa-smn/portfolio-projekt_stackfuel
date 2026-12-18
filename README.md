# MaintExtract: Rules, ML or AI Agent?

**From which level of messiness does an AI agent outperform a trained NER model at extracting entities from technicians' maintenance notes, and can text normalisation close that gap?**

Data science portfolio project, created as part of the Data Scientist training program at StackFuel (2026).

---

## Motivation

In many organisations, critical information is created where there is the least time to write it down: on the job. Technicians document maintenance work in short notes full of abbreviations, jargon and typos, e.g. `c/o hyd pump - leaking @ seal`. Analysis, planning and billing, however, need this information in structured form: which component, which state, which activity?

AI agents built on large language models promise to perform exactly this translation without any training. This project puts that promise to a sober test: what can they do compared to classical approaches, where do they fail, and what does it cost?

## Research Question

> From which messiness score (share of abbreviated or misspelled tokens) does an AI agent outperform a trained NER model at extracting the five MaintIE entity classes, and can a preceding text normalisation step compensate for this difference?

**Sub-questions**

1. How does the F1 score of the three approaches (rule-based, trained NER model, AI agent) change as the messiness score increases?
2. Which entity classes (PhysicalObject, Activity, State, Process, Property) lose the most performance as messiness increases?
3. How do accuracy and cost per 1,000 notes compare across the approaches?

**Variables**

| Variable | Source |
| --- | --- |
| Entity class (5 top-level classes) | MaintIE gold labels |
| F1 score per class and approach | Evaluation against MaintIE gold labels |
| Messiness score per note | Noise model learned from MaintNorm raw/normalised pairs |
| Cost per 1,000 notes | Token usage of the AI agent × published API price (assumption, documented) |

## Data

| Dataset | Content | Use |
| --- | --- | --- |
| [MaintIE](https://github.com/nlp-tlp/maintie) (LREC-COLING 2024) | 1,076 maintenance notes annotated by multiple annotators (entities and relations) plus 7,000 coarse-grained annotated texts; MIT license | Main dataset for training and evaluation |
| [MaintNorm](https://github.com/nlp-tlp/maintnorm) (W-NUT 2024) | 12,000 maintenance notes from three Australian mining organisations, annotated for lexical normalisation and token-level entity tagging | Measuring the "messiness" of texts and the normalisation step |

## Approach

The project follows the CRISP-DM process:

1. **Data understanding (EDA):** text lengths, distribution of entity classes, share of abbreviations and misspellings; development of a measure for how messy a text is.
2. **Data preparation:** a noise model learned from 494 abbreviation and misspelling patterns in MaintNorm is applied to the clean MaintIE gold notes at five levels (clean, half, realistic, high, extreme). The "realistic" level is calibrated so that its mean messiness (0.228) matches real MaintNorm test notes (0.229). Entity spans are remapped, so every noisy note keeps exact gold labels.
3. **Modelling:** three approaches, all evaluated on the same 1,076 gold notes per level:
   - **Rule-based:** dictionary lookup (longest match) built from the training labels
   - **Trained ML model:** conditional random field (sklearn-crfsuite) trained on 6,993 MaintIE silver notes (overlap with the gold set removed)
   - **AI agent:** Pydantic AI with Claude Haiku 5.5, typed output and 8 fixed few-shot examples from the training data. An evidence gate discards every entity whose text does not occur verbatim in the note and counts it as unsupported.
4. **Evaluation:** strict entity-level precision, recall and F1 per class, bootstrap confidence intervals, analysis by messiness level, a fair comparison without nested entities, error analysis, cost per 1,000 notes.
5. **Normalisation experiment:** a dictionary normaliser learned from MaintNorm rewrites noisy notes before rules and CRF see them. Two versions keep the test honest: one learned from the same data as the noise (upper bound) and one learned from other MaintNorm notes (independent).
6. **Deployment:** a small FastAPI service exposes the agent and the normalised CRF; an n8n workflow uses it to turn a submitted note into a structured row in a data table.

## Tech Stack

- **Python, Jupyter:** analysis, training, evaluation
- **uv:** reproducible environment (`pyproject.toml`, `uv.lock`)
- **pandas, sklearn-crfsuite:** data preparation and classical model
- **Pydantic AI, Claude Haiku 5.5:** AI agent with typed output
- **matplotlib:** visualisation
- **FastAPI, n8n (Docker):** API and workflow demo

## Project Structure

```
├── data/                        # raw and processed data (not in the repo)
├── notebooks/
│   ├── 01_eda.ipynb             # messiness of real maintenance notes
│   ├── 02_noise_model.ipynb     # noise model and five messiness levels
│   ├── 03_baselines.ipynb       # rule-based and CRF
│   ├── 04_agent.ipynb           # AI agent, comparison, error analysis
│   └── 05_normalisation.ipynb   # does normalisation close the gap?
├── src/portfolioprojekt_stackfuel/
│   ├── noise.py                 # noise model learned from MaintNorm
│   ├── baselines.py             # rule-based extractor and CRF
│   ├── agent.py                 # AI agent with Pydantic AI
│   ├── normalise.py             # dictionary normaliser learned from MaintNorm
│   ├── api.py                   # FastAPI service used by n8n
│   └── evaluate.py              # metrics and bootstrap
├── results/                     # metrics as CSV, charts
├── n8n/                         # workflow export, docker-compose, screenshots
└── README.md
```

## Results

![Does normalisation close the gap?](results/f1_normalisation.png)

**Short answer:** the AI agent is far more robust to messy notes than a trained CRF, but a simple dictionary normalisation in front of the CRF closes almost the entire gap.

| Approach | clean | half | realistic | high | extreme |
| --- | --- | --- | --- | --- | --- |
| Rule-based | 0.812 | 0.741 | 0.676 | 0.647 | 0.628 |
| CRF | 0.805 | 0.752 | 0.715 | 0.701 | 0.697 |
| CRF + normalisation (independent) | 0.797 | 0.798 | 0.797 | 0.790 | 0.792 |
| AI agent | **0.820** | **0.807** | **0.807** | **0.801** | **0.802** |
| AI agent without nested entities (fair) | 0.775 | 0.763 | 0.763 | 0.758 | 0.759 |

*Micro F1 on 1,076 MaintIE gold notes per messiness level (share of abbreviated or misspelled tokens: 0, 0.12, 0.23, 0.26, 0.29), strict entity matching. 95% bootstrap confidence intervals in the notebooks.*

**Key findings**

- **Robustness:** from clean to extreme messiness the agent loses 0.018 F1, the CRF 0.108 and the rule-based baseline 0.184.
- **Crossover:** on clean text all approaches are tied. From the first noisy level on, the agent is ahead of the plain CRF with non-overlapping confidence intervals.
- **Normalisation closes the gap:** with a dictionary normaliser learned from other MaintNorm notes, the CRF stays at about 0.79–0.80 on every level. At realistic messiness it reaches 0.797 [0.784–0.809] versus 0.807 [0.796–0.818] for the agent; the difference is not significant.
- **Fair comparison:** about half of the agent's lead comes from nested entities (e.g. *air filters* and *filters*), which flat sequence tagging cannot output. Without them, the normalised CRF is better than the agent on every level (0.797 vs. 0.763 at realistic messiness).
- **Classes:** the agent is strongest for Activity (0.947) and State (0.842), but weak for Property (0.529 vs. 0.928 for the normalised CRF). Error analysis shows the cause is dataset-specific labelling conventions (the noun *crack* is Property, the adjective *cracked* is State), not language understanding.
- **Evidence:** only 8–12 extracted quotes per level did not occur in the note. The agent almost never invents text.
- **Cost:** about 0.22 USD per 1,000 notes for the agent (Claude Haiku 5.5, December 2026 prices). Rules and CRF are practically free at inference time.

**Recommendation**

| Situation | Recommended approach |
| --- | --- |
| Labelled training data and a normalisation dictionary exist | Normaliser + CRF: as accurate, free, runs locally, no data leaves the company |
| No labelled data or no dictionary, many unknown abbreviations | AI agent with typed output and evidence check |
| Nested entities are needed | AI agent |

Details: [`notebooks/04_agent.ipynb`](notebooks/04_agent.ipynb) and [`notebooks/05_normalisation.ipynb`](notebooks/05_normalisation.ipynb).

## Demo: n8n workflow

A technician submits a note in a web form; n8n sends it to the MaintExtract API, stores the structured result in a data table and shows it on a confirmation page. Notes where nothing was found, or where the agent quoted text that is not in the note, are flagged with `needs_review`.

![n8n workflow](n8n/workflow.png)

| AI agent | Normaliser + CRF |
| --- | --- |
| ![Agent result](n8n/form_agent.png) | ![CRF result](n8n/form_crf.png) |

The same note, `a/c u/s in cabin, chk compressor`, shows both approaches in practice: the normaliser expands *a/c* and *u/s* correctly, but does not know *chk* (check), so the CRF labels it as a PhysicalObject. The agent recognises it as an Activity.

![Data table with results](n8n/data_table.png)

**Run it locally**

```bash
uv sync
echo "ANTHROPIC_API_KEY=..." > .env                                  # only needed for the agent
uv run uvicorn portfolioprojekt_stackfuel.api:app --port 8000        # terminal 1
docker compose -f n8n/docker-compose.yml up -d                       # terminal 2, then open http://localhost:5678
```

In n8n, create a data table `maintenance_notes` (columns: note, approach, processed_text, entities, needs_review, cost_usd) and import [`n8n/maintextract_workflow.json`](n8n/maintextract_workflow.json). The API documentation is available at http://localhost:8000/docs. The data folders `data/maintie` and `data/maintnorm` must contain the two public datasets.

## Limitations

- The data comes from a single industry (mining maintenance) and is in English. Transfer to other industries or languages is not tested.
- The messiness levels are created with a noise model learned from MaintNorm, not taken from naturally messy gold notes. Real notes contain variants that no dictionary knows, so the normaliser's benefit is likely overestimated and the agent's advantage underestimated.
- The normaliser is a context-free dictionary (one meaning per spelling); the independent version still comes from the same domain and companies.
- The AI agent's results depend on the model (Claude Haiku 5.5), the prompt and the few-shot examples; only one version of each was tested. The prompt contains typical abbreviations and class examples, which the baselines do not get. The prompt was not tuned on test errors.
- API prices are a documented assumption as of December 2026.

## Background

This project carries ideas from my bachelor's thesis (an agent system for the traceable verification of AI-generated texts) over to a practical problem: AI outputs should not just be plausible, but backed by evidence and measurable.

## Author

Lisa Simon · B.Sc. Digital Technologies and Coding (Software Engineering) · Data Scientist (StackFuel)

## References

- Bikaun, T. K., French, T., Stewart, M., Liu, W., & Hodkiewicz, M. (2024). MaintIE: A fine-grained annotation schema and benchmark for information extraction from maintenance short texts. In *Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024)* (pp. 10939–10951). ELRA and ICCL. https://aclanthology.org/2024.lrec-main.954/
- Bikaun, T., Hodkiewicz, M., & Liu, W. (2024). MaintNorm: A corpus and benchmark model for lexical normalisation and masking of industrial maintenance short text. In *Proceedings of the Ninth Workshop on Noisy and User-generated Text (W-NUT 2024)* (pp. 68–78). Association for Computational Linguistics. https://doi.org/10.18653/v1/2024.wnut-1.7
