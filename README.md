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
2. **Data preparation:** normalisation (expanding abbreviations, unifying spellings), tokenisation, train/test split.
3. **Modelling:** three approaches with an identical output schema:
   - **Rule-based:** regex and dictionaries as a simple baseline
   - **Trained ML model:** named entity recognition with spaCy or CRF, trained on MaintIE
   - **AI agent:** Pydantic AI with typed output; every extracted field carries the supporting text span, and fields without evidence are marked as "uncertain"
4. **Evaluation:** precision, recall and F1 per entity class, bootstrap confidence intervals, analysis by messiness level, error analysis, cost per text.
5. **Outcome:** a recommendation on when to use which approach.
6. **Demo (optional):** an n8n workflow that receives a new note, calls the best model and stores the structured result.

## Tech Stack

- **Python, Jupyter:** analysis, training, evaluation
- **pandas, scikit-learn, spaCy:** data preparation and classical models
- **Pydantic / Pydantic AI:** shared output schema and AI agent
- **matplotlib / seaborn:** visualisation
- **n8n:** optional practical demo

## Project Structure

```
├── data/              # raw and processed data (not in the repo, see setup)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_baselines.ipynb
│   ├── 04_agent.ipynb
│   └── 05_evaluation.ipynb
├── src/
│   ├── schema.py      # shared Pydantic output schema
│   ├── rules.py       # rule-based extraction
│   ├── ml_model.py    # trained NER model
│   ├── agent.py       # AI agent with Pydantic AI
│   └── evaluate.py    # metrics and bootstrap
├── results/           # metrics, charts, error analysis
├── n8n/               # optional demo workflow
└── README.md
```

## Results

*To follow once the evaluation is complete.*

## Limitations

- The data comes from a single industry (mining maintenance) and is in English. Transfer to other industries or languages is not tested.
- The AI agent's results depend on the language model and prompt used. Model and prompt version are documented for every run.

## Background

This project carries ideas from my bachelor's thesis (an agent system for the traceable verification of AI-generated texts) over to a practical problem: AI outputs should not just be plausible, but backed by evidence and measurable.

## Author

Lisa Simon · B.Sc. Digital Technologies and Coding (Software Engineering) · Data Scientist (StackFuel)

## References

- Bikaun, T. K., French, T., Stewart, M., Liu, W., & Hodkiewicz, M. (2024). MaintIE: A fine-grained annotation schema and benchmark for information extraction from maintenance short texts. In *Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024)* (pp. 10939–10951). ELRA and ICCL. https://aclanthology.org/2024.lrec-main.954/
- Bikaun, T., Hodkiewicz, M., & Liu, W. (2024). MaintNorm: A corpus and benchmark model for lexical normalisation and masking of industrial maintenance short text. In *Proceedings of the Ninth Workshop on Noisy and User-generated Text (W-NUT 2024)* (pp. 68–78). Association for Computational Linguistics. https://doi.org/10.18653/v1/2024.wnut-1.7
