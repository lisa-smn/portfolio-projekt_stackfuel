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
5. **Outcome:** a recommendation on when to use which approach.
6. **Demo (optional):** an n8n workflow that receives a new note, calls the best model and stores the structured result.

## Tech Stack

- **Python, Jupyter:** analysis, training, evaluation
- **uv:** reproducible environment (`pyproject.toml`, `uv.lock`)
- **pandas, sklearn-crfsuite:** data preparation and classical model
- **Pydantic AI, Claude Haiku 5.5:** AI agent with typed output
- **matplotlib:** visualisation
- **n8n:** optional practical demo

## Project Structure

```
├── data/                        # raw and processed data (not in the repo)
├── notebooks/
│   ├── 01_eda.ipynb             # messiness of real maintenance notes
│   ├── 02_noise_model.ipynb     # noise model and five messiness levels
│   ├── 03_baselines.ipynb       # rule-based and CRF
│   └── 04_agent.ipynb           # AI agent, comparison, error analysis
├── src/portfolioprojekt_stackfuel/
│   ├── noise.py                 # noise model learned from MaintNorm
│   ├── baselines.py             # rule-based extractor and CRF
│   ├── agent.py                 # AI agent with Pydantic AI
│   └── evaluate.py              # metrics and bootstrap
├── results/                     # metrics as CSV, charts
└── README.md
```

## Results

![Entity extraction F1 vs. messiness](results/f1_vs_messiness.png)

**The AI agent is the only approach whose accuracy does not fall as notes get messier.** From clean to extreme messiness it loses 0.018 F1, the CRF loses 0.108 and the rule-based baseline 0.184.

| Messiness | Rule-based | CRF | AI agent [95% CI] |
| --- | --- | --- | --- |
| clean (0.00) | 0.812 | 0.805 | 0.820 [0.809–0.830] |
| half (0.12) | 0.741 | 0.752 | 0.807 [0.795–0.817] |
| realistic (0.23) | 0.676 | 0.715 | 0.807 [0.796–0.818] |
| high (0.26) | 0.647 | 0.701 | 0.801 [0.790–0.812] |
| extreme (0.29) | 0.628 | 0.697 | 0.802 [0.791–0.812] |

*Micro F1 on 1,076 MaintIE gold notes per level, strict entity matching, 95% bootstrap confidence intervals.*

**Key findings**

- **Crossover:** on clean text all three approaches are tied. From the first noisy level (messiness 0.12) on, the agent is ahead and the confidence intervals no longer overlap.
- **Fair comparison:** about half of the lead comes from nested entities (e.g. *air filters* and *filters*), which flat sequence tagging cannot output. Without them the agent still scores 0.763 [0.751–0.774] at realistic messiness versus 0.715 [0.700–0.730] for the CRF.
- **Classes:** the agent is far better at Activity (0.947 vs. 0.822) and State (0.842 vs. 0.703), but much worse at Property (0.529 vs. 0.896). Error analysis shows the cause is not language understanding but dataset-specific annotation conventions, e.g. the noun *crack* is labelled Property while the adjective *cracked* is State. The CRF learns such rules from 7,000 examples; the agent only sees 8.
- **Evidence:** only 8–12 extracted quotes per level did not occur in the note. The agent almost never invents text.
- **Cost:** about 0.22 USD per 1,000 notes (Claude Haiku 5.5, December 2026 prices). The full experiment cost about 1.20 USD.

**Recommendation:** for messy, real-world notes an LLM agent with typed output and an evidence check is the more accurate choice at very low cost. Where a dataset has strict labelling conventions and enough labelled data, a trained model remains competitive for those classes, and a combination of both is worth testing.

Details, error analysis and limitations: [`notebooks/04_agent.ipynb`](notebooks/04_agent.ipynb).

**Still open:** sub-question on whether text normalisation (MaintNorm) closes the gap for the CRF.

## Limitations

- The data comes from a single industry (mining maintenance) and is in English. Transfer to other industries or languages is not tested.
- The messiness levels are created with a noise model learned from MaintNorm, not taken from naturally messy gold notes.
- The AI agent's results depend on the model (Claude Haiku 5.5), the prompt and the few-shot examples; only one version of each was tested. The prompt contains typical abbreviations and class examples, which the baselines do not get. The prompt was not tuned on test errors.
- API prices are a documented assumption as of December 2026.

## Background

This project carries ideas from my bachelor's thesis (an agent system for the traceable verification of AI-generated texts) over to a practical problem: AI outputs should not just be plausible, but backed by evidence and measurable.

## Author

Lisa Simon · B.Sc. Digital Technologies and Coding (Software Engineering) · Data Scientist (StackFuel)

## References

- Bikaun, T. K., French, T., Stewart, M., Liu, W., & Hodkiewicz, M. (2024). MaintIE: A fine-grained annotation schema and benchmark for information extraction from maintenance short texts. In *Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024)* (pp. 10939–10951). ELRA and ICCL. https://aclanthology.org/2024.lrec-main.954/
- Bikaun, T., Hodkiewicz, M., & Liu, W. (2024). MaintNorm: A corpus and benchmark model for lexical normalisation and masking of industrial maintenance short text. In *Proceedings of the Ninth Workshop on Noisy and User-generated Text (W-NUT 2024)* (pp. 68–78). Association for Computational Linguistics. https://doi.org/10.18653/v1/2024.wnut-1.7
