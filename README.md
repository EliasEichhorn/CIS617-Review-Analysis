# Kansas City DMV: What 200 Google Reviews Tell Us

Text analytics on Google Maps reviews of the **Kansas City DMV license office** (Plaza area, Kansas City, MO): descriptive statistics, Bag of Words, Named Entity Recognition, sentiment (VADER), topic modeling (TF-IDF + LDA), summarization (TextRank and Pegasus) and a retrieval-augmented (RAG) question-answering setup.

* Notebook: [`KC_DMV_Reviews_Text_Analytics.ipynb`](KC_DMV_Reviews_Text_Analytics.ipynb) (Colab, all Units 2-7 in one file, API keys and personal paths removed)
* Data: [`data/reviews.csv`](data/reviews.csv), anonymized: review number, month, stars and review text only (no reviewer names, IDs, profile links or photos)

> **How the numbers below were produced.** Every figure comes from running the notebook's own code (same stop-word lists, same settings, `random_state=0`) on the 200 downloaded reviews. The RAG generation step (Unit 7, a 3B-parameter chat model) was **not** executed for this report; only its counting step was. See [Limitations](#limitations).

---

## 1. The business

The **Kansas City DMV** is a Missouri Department of Revenue **driver license and motor vehicle office** at the Plaza-area location in Kansas City, MO. It issues and renews driver licenses and IDs (including CDL and Real ID), registers vehicles, and sells plates and tags. It is a public service that customers *must* use, so competition is not the issue: the customer's experience, staff, wait and process clarity are the product.

* Google rating: **3.0 stars from 952 reviews**.
* The business has **not replied to any** of the 200 sampled reviews (0 owner responses).

## 2. The review dataset

| Item | Value |
|---|---|
| Source | Google Maps reviews, downloaded with the Apify Google Maps reviews scraper |
| Reviews downloaded | 200 (newest first) |
| Period covered | 17 Jul 2024 - 4 Nov 2026 |
| Reviews with text | **155** (45 are star-only, 22.5%) |
| Average rating (all 200) | **3.11** (text reviews only: 2.95; star-only reviews: 3.67) |
| Review length (words) | mean 56.6, median 30, 75th percentile 64, max 802 |
| Language | English |

Rating distribution: the ratings are **polarized**, not "average".

| Stars | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Reviews | 78 (39%) | 9 | 8 | 23 | 82 (41%) |

![Rating distribution](images/u2_rating_distribution.png)
![Reviews per month](images/u2_reviews_per_month.png)

A 3.0 average hides two groups of customers who had opposite visits. Everything below tries to explain *what separates them*.

---

## 3. Executive summary: every step of the notebook

### Unit 2: Descriptive statistics and Bag of Words

**What was done.** Counted reviews, computed ratings and length, then counted words after lowercasing, removing punctuation and English stop words.

![Review length](images/u2_review_length.png)
![Top words](images/u2_top_words.png)

| Word | get | dmv | license | people | go | told | time | one | lady | wait |
|---|---|---|---|---|---|---|---|---|---|---|
| Count | 56 | 55 | 42 | 42 | 39 | 34 | 33 | 31 | 30 | 30 |

![Heatmap of top words by review](images/u2_heatmap.png)

**Meaning.** Customers write about *getting* a license, about *people* (staff, "lady"), about *time* and *waiting*, and about being *told* something (rules, documents, redirections). Reviews are short (half have 30 words or fewer) but a few are very long, usually angry, multi-step stories. About 100 text reviews is enough to see patterns but not to prove small differences.
**Weakness.** Bag of Words cannot read "not good" or tell "wait" in "no wait!" from "waited 2 hours" (see sentiment below).
**Apply.** Treat *staff interaction*, *time* and *instructions* as the three things the office is judged on, and track them monthly.

### Unit 3: Named Entity Recognition (spaCy)

**What was done.** spaCy `en_core_web_sm` tagged 375 entities. Cleaning (as in the notebook) removed numbers (`CARDINAL`, `ORDINAL`) and platform names, leaving **288 entities in 93 reviews**.

![Entities by category](images/u3_entities_by_category.png)

| Category | ORG | TIME | DATE | PERSON | GPE | MONEY | other |
|---|---|---|---|---|---|---|---|
| Entities | 93 | 69 | 52 | 29 | 17 | 8 | 20 |

Most frequent: `DMV` (35), `CDL` (8), `today` (7), `the Department of Revenue` (6), `Missouri` (6), staff first names **Anessa** (5), **LaSarah** (3), **Iyana** (3), and `30 minutes` (4).

**Meaning.** Customers name individual employees, mostly to *thank* them, and they mention specific services (CDL) and the state agency. 69 `TIME` entities ("30 minutes", "an hour") show how often the visit is told as a time story. Model mistakes to be aware of: office names sometimes tagged as people/places, and other offices (North Kansas City, Raytown, 82nd & State) appear in reviews of this one.
**Apply.** Recognize the named employees (all 8 reviews naming them are 5 stars, see section 4), use their practices as the training model, and watch other-office names because they signal customers comparing offices.

### Unit 4: Sentiment analysis (NLTK VADER)

**What was done.** Each of the 155 text reviews received `neg`, `neu`, `pos` and `compound` scores.

| Score | mean | std | min | median | max |
|---|---|---|---|---|---|
| compound | 0.207 | 0.645 | -0.973 | 0.421 | 0.998 |
| pos | 0.165 | 0.179 | 0 | 0.111 | 0.864 |
| neg | 0.083 | 0.129 | 0 | 0.038 | 0.767 |
| neu | 0.752 | 0.179 | 0.136 | 0.777 | 1.0 |

![Sentiment histograms](images/u4_sentiment_histograms.png)
![Sentiment relationships](images/u4_sentiment_kde.png)

Correlations: positive vs. neutral **-0.74** (neutral words crowd out positive ones), positive vs. negative -0.36, compound vs. positive 0.68, compound vs. negative -0.60.

57.4% of reviews are positive (compound above 0.05) and 31.6% negative.

**Sentiment vs. stars:**

| Stars | Reviews | Mean compound | Median |
|---|---|---|---|
| 1 | 69 | -0.27 | -0.32 |
| 2 | 8 | -0.04 | 0.00 |
| 3 | 3 | 0.32 | 0.00 |
| 4 | 12 | 0.69 | 0.75 |
| 5 | 63 | 0.66 | 0.84 |

![Sentiment by rating](images/u4_sentiment_by_rating.png)

**Meaning.** Spearman correlation between stars and sentiment is **0.70**: they mostly agree. Where they do not is informative: **16** reviews of 1-2 stars have clearly positive wording (sarcasm, or praising staff while hating the process) and **5** reviews of 4-5 stars have negative wording (a good outcome after a bad wait). 1-star reviews average only -0.27, i.e. even angry reviewers use polite words.
**Apply.** Use the *text* sentiment to catch reviews the star average hides, and read the mismatch cases first: they point to "good people, bad process" situations.

### Unit 5: Topic modeling (TF-IDF + LDA)

**What was done.** Stop words extended with `good, great, nice, best, bar, place, awesome`; 2, 3 and 4 themes tried; 3 kept for the full set. The most common non-stop words appear in: dmv 26% of reviews, get 25%, people 21%, time 19%, wait 16%, license 15%, line 14%, friendly 14%, staff 14%, **rude 12%**.

| Theme (3-theme model) | Top words | Reviews closest |
|---|---|---|
| 1 Facility / documents | small, crowded, work, fair, clerks, problem, state, documents | 13 |
| 2 Staff experience | dmv, rude, get, staff, experience, helpful, friendly, wait | 125 |
| 3 Pace / other offices | hate, think, easy, fastest, crowded, work, raytown, process | 17 |

**The 46 most negative reviews** (30%; all contain negative words, average 1.65 stars):

| Theme | Top words |
|---|---|
| 1 | rude, hate, super, worst, expected, service, dmv, easy |
| 2 | like, people, rude, license, employees, lady, hate, would |
| 3 | fast, experience, ever, never, star, dmv, told, id |

**The 46 most positive reviews** (average 4.72 stars):

| Theme | Top words |
|---|---|
| 1 | staff, people, gracious, friendly, dmv, service, fairly, helpful |
| 2 | experience, thank, super, friendly, long, helpful, lady, dmv |
| 3 | time, helpful, friendly, dmv, make, easy, raytown, minutes |

**Meaning.** One theme dominates and is a **single dimension of staff behavior**: *rude* on the negative side, *friendly / helpful / gracious* on the positive side. *Waiting* appears in both groups ("long" even shows up inside the positive themes), so a wait alone does not decide the review. The third negative theme is about being **told** the wrong or inconsistent thing ("told", "id", "never").
**Apply.** Staff courtesy and clear, consistent instructions are the main levers. Wait time matters, but only matters badly if it comes with poor treatment or no information.

### Unit 6: Text summarization (TextRank and Pegasus)

**What was done.** The 10 longest 5-star and the 10 longest 1-star reviews were summarized two ways: TextRank (copies 3 key sentences) and `google/pegasus-xsum` (writes one new sentence, 10-40 tokens).

| Group | Review (avg words) | TextRank (avg words) | Pegasus (avg words) |
|---|---|---|---|
| Highest rated | 148 | 52 | 17 |
| Lowest rated | 251 | 64 | 12 |

Examples:

| Stars | TextRank (extract) | Pegasus (generated) |
|---|---|---|
| 5 | "...LaSarah at this location offered a level of customer service above and beyond and got me taken care of for my tags in the same fell swoop..." | "LaSarah at this location offered a level of customer service above and beyond..." |
| 5 | "I want to give a big thank you to Iyana at the DMV front desk for providing such excellent customer service!..." | "I recently went to the Department of Motor Vehicles (DMV) to get my learner's permit." |
| 1 | "No ability to create appointments online, but then when you arrive there are screens showing you how to create an appt. Their manager is running the license section by herself..." | "This is the worst DMV I've ever been to." |
| 1 | "The level of inefficiency is truly Soviet era bad..." | "The Department of Motor Vehicles in **Jefferson City** is a disgrace." |
| 1 | "...a legal resident... staff member did not appear familiar with immigration forms or USCIS notices..." | "...using the Department of Motor Vehicles in **Sacramento** to renew my driver's license." |

**Meaning.** The high-rated summaries praise *named staff, kindness and quick service*; the low-rated ones describe *no online appointments, a single supervisor covering the counter, system outages, conflicting instructions (ID vs. license, paperwork, out-of-state IDs)*. TextRank is faithful but long and keeps incidental sentences. **Pegasus is short and readable but invented facts**: "Sacramento", "Jefferson City" and a "Tuesday" that are not in the source reviews, and it dropped the actual complaint in several cases ("This is the worst DMV I've ever been to" with no reason).
**Apply.** Use TextRank (or a human) for anything that goes to the office manager; do not forward generative summaries without checking them against the source.

### Unit 7: Asking the reviews questions (RAG)

**What was done.** The notebook builds sentence embeddings for every review, retrieves the 5 closest to a question and lets a language model answer with citations. Its "where RAG breaks" test was reproduced as a plain count over all text reviews: reviews mentioning *wait / long / hour / line / slow / forever / appointment*:

| Group | Reviews mentioning wait-type words |
|---|---|
| All text reviews | **69 of 155 (44.5%)** |
| 1-2 star reviews | **40 of 77 (51.9%)** |

**Meaning.** A "how many complain about the wait?" question needs *all* reviews. RAG reading only 5 (or 30) reviews can only guess; the counting method gives the real answer: roughly **half** of the dissatisfied reviews mention waiting. RAG is good for "what do customers say about X?", poor for "how many".
**Apply.** For the office manager: use RAG for exploring and finding quotes, counting/dashboards for numbers, and always check the cited reviews.

---

## 4. Text analytics together with numerical analysis

The text methods become much more useful when joined to the star ratings and dates (non-textual data). The notebook does this in Unit 4 (VADER vs. stars, Spearman 0.70) and, below, with the topic keywords and the entities.

**A. Topic keywords vs. stars** (Mann-Whitney test, 155 text reviews):

| Topic found in the text | Reviews | Avg stars when mentioned | Avg stars when not | % 1-2 star | Significant? |
|---|---|---|---|---|---|
| "rude" | 21 | **1.24** | 3.22 | 90.5% | yes, p < 0.001 |
| friendly / helpful / kind / nice | 48 | **4.15** | 2.41 | 18.8% | yes, p < 0.001 |
| appointment / online / schedule / book | 13 | **1.92** | 3.04 | 76.9% | yes, p = 0.04 |
| "wait" | 37 | 2.78 | 3.00 | | **no, p = 0.80** |
| broader wait/line/time words | 78 (50%) | 2.91 | 2.99 | 52.6% | no |

![Average stars when a topic is mentioned](images/text_x_numeric_buckets.png)

**B. Entities vs. stars.** The **8 reviews** naming **Anessa, LaSarah or Iyana** are all **5 stars**. The agency name "Department of Revenue" / "DoR" appears repeatedly (9 times) but in a single 1-star review, so it is one customer's story, not a pattern; "CDL" reviews average 5.0.

**What each method alone would say**

* Stars alone: "3.0, mediocre". Nothing about why, and not that the average is two opposite groups (39% 1-star, 41% 5-star).
* Text alone: "half of reviews talk about waiting". True, but it points to the wrong fix, because the people who wait and are happy and the ones who wait and are angry look the same in the text.

**Together:** the numbers show waiting is *not* what separates 1-star from 5-star visits (p = 0.80), while **rudeness** (1.24 vs. 3.22 stars), **friendliness** (4.15 vs. 2.41), **appointments** (1.92 vs. 3.04) and **named staff** (5.0) do. That tells the office where to spend money and attention: coaching and recognition, a working appointment/check-in flow, and clear instructions, rather than only chasing a shorter wait. It also lets the business (a) quantify the value of a behavior in stars, (b) track topic-level ratings by month, and (c) find reviews whose text and stars disagree (21 cases).

---

## 5. Conclusion and operational steps

The Kansas City DMV is not a "3-star office". It is an office where **customers who meet a courteous, helpful clerk give 5 stars, and customers who meet rude treatment, inconsistent instructions or a broken appointment/check-in process give 1 star**; the length of the wait is roughly equally common in both groups.

**Operational steps**

1. **Make courtesy a managed metric.** Customer-service coaching for front-counter staff, a short script for explaining delays and requirements, and monthly tracking of the share of reviews containing "rude" (13.5% of text reviews now) and "friendly/helpful" (31%).
2. **Recognize and copy the best performers.** Employees named in 5-star reviews (Anessa, LaSarah, Iyana) should be recognized publicly and used to train others; their approach (patience, explaining, solving the whole visit in one go) is in the TextRank summaries.
3. **Fix the appointment and check-in flow.** Reviews mentioning appointments average 1.92 stars. Make online appointments or text check-in work the same way every day, make the screen/signage consistent with what staff actually do, and make quoted wait times accurate (a customer was removed from the queue after an over-quoted time).
4. **Give one clear answer on documents.** Publish a checklist (Real ID, name change, out-of-state ID, immigrant/USCIS documents, lost ID) and train staff that the same question gets the same answer; many 1-star stories are "I was told X, then Y".
5. **Communicate delays and outages.** Post system-down, staffing and line information (doors, text updates, signage). Waiting is not the cause of low stars, being left without information is.
6. **Reply to reviews.** 0 of 200 reviews received an owner response. Answer every 1-2 star review with a concrete step, and thank staff by name in 5-star ones.
7. **Monitor continuously with both methods.** Re-run the notebook monthly: ratings and sentiment by topic, new entities, and a counting dashboard for "how many" questions. Use RAG only for exploration with citation checks, and TextRank (not Pegasus) for summaries given to managers.
8. **Collect more text.** 22.5% of ratings have no text; a short follow-up question ("what was the main reason for your rating?") would raise the sample above 155 reviews.

## Limitations

* Only 155 text reviews, from a self-selected group (people with strong opinions post reviews); differences such as the appointment result (p = 0.04) are suggestive, not conclusive.
* VADER is lexicon-based and misses sarcasm; spaCy's small model mislabels some entities; LDA with few documents is unstable (the 3-theme result is not identical to the 2- or 4-theme result).
* Some reviews are about other DMV offices (NKC, Raytown, 82nd & State, other states).
* Unit 7's chat model (about 6 GB of models, GPU needed) was not run for this report; its example questions and answers are not reproduced here. Run the notebook on a Colab T4 to see them.
* Keyword buckets are simple regular expressions and over/under count some mentions.

## How to reproduce

1. Open the notebook in Google Colab, choose a T4 GPU runtime.
2. Upload `data/reviews.csv` to your Google Drive (any folder), or let the notebook ask you to upload it.
3. Run all cells. To download fresh reviews instead, fill `place_id` and `api_key` in the Unit 2 cell with your own Apify values (kept as placeholders here; never commit them).
