# Topic: Shortcut Learning and Temporal Robustness in Text Classification of Rocket Engineering Reports

**Main Question: Do AI models learn rocket engineering, or just programme names?**

This project sorts NASA technical reports into six rocket engineering areas by reading their titles and abstracts. It then tests whether the models understand the engineering or only recognise names such as Ares and SLS.

> **Status:** work in progress. Data collection, cleaning, exploration and preprocessing are complete. Model training and the two robustness tests come next.

## Research questions

1. **Performance:** does a pre-trained Transformer (DistilBERT) classify reports better than models that only count words?
2. **Shortcut learning:** how much do the models depend on programme names instead of engineering content?
3. **Temporal robustness:** how much does performance fall when a model is trained on older reports and tested on newer ones?

## Data

`ntrs_raw.csv` contains the 19,151 NASA report records used in this project. After cleaning, 14,706 reports from 1935 to 2026 remain.

| Area | Reports |
|---|---:|
| Spacecraft Design | 3,930 |
| Propulsion and Power | 3,206 |
| Astrodynamics | 2,400 |
| Ground Support | 2,216 |
| Propellants and Fuels | 1,647 |
| Launch Vehicles | 1,307 |
| **Total** | **14,706** |

![Number of reports in each engineering area](figure%201.png)

**Source:** NASA STI Compliance and Distribution Services, through the [NASA Technical Reports Server (NTRS)](https://ntrs.nasa.gov) API. Each record keeps the rights stated on its NTRS page.

## Early findings

These come from exploring the data, before any model was trained.

- **Programme names could be a shortcut:** 41% of Launch Vehicles reports name a recent NASA programme, compared with 1% to 7% in the other areas.
- **The names are tied to time:** 677 reports from 2004 onwards mention Ares or SLS, but only 8 earlier reports do.
- **The mix of topics changes:** Launch Vehicles make up 2.8% of reports up to 2003 and 18.2% from 2004.

## Method

![Project pipeline](figure%202.png)

| Step | Approach |
|---|---|
| Baseline | TF-IDF with Multinomial Naïve Bayes |
| Classical model | TF-IDF with Logistic Regression |
| Transformer | DistilBERT, fine-tuned on the reports |
| Explainability | LIME |
| Main measure | Macro F1, because the classes are imbalanced |
| Test 1 | Remove programme names, with random word removal as a control |
| Test 2 | Train on reports up to 2003, then test on reports from 2004 |

![DistilBERT model architecture](figure%203.png)

## Files

| File | Contents |
|---|---|
| `NASA_Rocket_Reports_Milestone1.ipynb` | All code, explanations and results so far |
| `ntrs_raw.csv` | Report records collected from NASA |
| `figure 1.png` | Number of reports in each area |
| `figure 2.png` | Project pipeline |
| `figure 3.png` | DistilBERT model architecture |
| `wordclouds.png` | Most frequent words in each area |

The training, validation and test files are not stored here because the notebook creates them.

## How to run

1. Download or clone this repository.
2. Keep `ntrs_raw.csv` in the same folder as the notebook.
3. Install the libraries: `pip install notebook requests pandas matplotlib scikit-learn nltk wordcloud`
4. Open `NASA_Rocket_Reports_Milestone1.ipynb` in Jupyter Notebook.
5. Choose **Kernel → Restart Kernel and Run All Cells**.

## Progress

- [x] Collect the reports from NASA
- [x] Clean and label the data
- [x] Explore the data
- [x] Preprocess the text and create the data splits
- [ ] Train Naïve Bayes and Logistic Regression
- [ ] Fine-tune DistilBERT
- [ ] Run the programme name and time tests
- [ ] Explain the predictions with LIME

## Author

**Sakshyam Prabhat Adhikari**

BSc (Hons) Computing with AI, Islington College, Kathmandu, Nepal

Coursework for CC6057 Applied Machine Learning. This project is not affiliated with or endorsed by NASA.
