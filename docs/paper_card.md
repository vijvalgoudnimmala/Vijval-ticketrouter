# Paper card — fastText (Joulin et al., 2016)

## Input → output
A sentence or document represented as a bag of n-gram features ($x_1, \dots, x_N$) → probability distribution over predefined classes (queues).

## Model in 4 lines (embeddings, average, linear, softmax)
1. Look up an embedding vector for every word (and word pair/bigram) in weight matrix $A$.
2. Average all those vectors into one hidden vector of size $h$.
3. Multiply by a linear layer $B$ to produce one score (logit) per class.
4. Apply softmax to convert logits into class probabilities.

## Training recipe (paper value | our value | why different)
| Setting | Paper value | Our value | Why different |
|---|---|---|---|
| h | 10 | 10 | Same as paper |
| epochs | 5 | 5 | Same as paper |
| lr | from {0.05, 0.1, 0.25, 0.5}, linear decay | 0.5 (linear decay) | Top of paper's grid |
| optimiser | SGD | SGD | Same as paper |
| n-grams | unigrams + bigrams | unigrams + bigrams | Same as paper |
| hash buckets | 10M | 200,000 | Smaller table to run fast in Colab CPU/RAM |

## Number to reproduce (AG News, Table 1)
| Variant | Paper | Ours | Gap |
|---|---|---|---|
| h=10 | 91.5 | | |
| h=10 + bigrams | 92.5 | | |

## What the paper does NOT tell us
- Exact tokenizer, lowercasing rules, and minimum word count for AG News (only mentions min count 100 for YFCC100M).
- Exact hash function implementation (only cites Mikolov et al., 2011).
- Exact batch size (uses asynchronous single-example CPU SGD).
- How to handle imbalanced queues, confidence calibration, or production drift monitoring.

## Plan for the customer's data
Reproduce fastText on AG News (official split) first to validate our code, then switch to SupportDesk tickets (`Tobi-Bueck/customer-support-tickets`, English, top 6 queues) and compare accuracy, macro-F1, and latency against a TF-IDF + Logistic Regression baseline.
