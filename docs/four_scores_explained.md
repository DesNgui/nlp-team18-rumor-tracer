# How each baseline turns a chain message into a score

The team plan asked for this: "input is a chain message → pipeline X → score".

## The same frame for all four

**Input:** one hop's message (the child), plus the message before it (the parent) and the original passage (the root).

**Output:** 6 scores from 0 to 1, one for each team flag. They cover contradiction, addition and omission, each judged against the parent and against the root.

**Steps every model shares:**
1. Split the messages into sentences.
2. Compare each child sentence with the reference.
3. The message's contradiction or addition score is its **highest** sentence score. One bad sentence is enough to flag the message.
4. Omission works the other way round. For each sentence of the reference, ask how badly it is missing from the child; the omission score is the highest.
5. A threshold turns each score into yes or no. The threshold is tuned on the team's flags with 5-fold cross-validation by passage.

## The four pipelines

**1. TF-IDF + logistic regression (word overlap)**
- **Pipeline:**
  - Each child sentence is matched to the reference sentence with the most shared words.
  - The features are which words match or differ, the overlap score, and the share of new words in each direction.
  - A logistic regression trained on synthetic chains turns them into P(contradiction) and P(addition).
  - Omission = 1 − the best word overlap of each reference sentence.
- **Good at:** cheap; spots missing or new words.
- **Blind to:** meaning. "Profit rose 8%" and "profit fell 8%" share almost every word.

**2. Sentence-BERT (meaning similarity)**
- **Pipeline:**
  - Each child sentence becomes a meaning vector (all-MiniLM-L6-v2) and is compared with the closest reference sentence.
  - Addition score = 1 − similarity.
  - Omission = 1 − the best similarity of each reference sentence.
  - The SBERT + LR variant puts a classifier on the vectors.
- **Good at:** recognising paraphrases.
- **Blind to:** contradictions, because opposite statements have similar vectors. SBERT cosine gives no contradiction score at all.

**3. DeBERTa-v3 NLI (does the reference imply it?)**
- **Pipeline:**
  - A model trained on natural language inference reads (reference message, child sentence).
  - It outputs P(entails), P(neutral) and P(contradicts).
  - Contradiction = P(contradicts). Addition = P(neutral), meaning the reference doesn't say it.
  - Omission runs the other way: with the child message as premise, 1 − P(the child entails the reference sentence).
- **Good at:** contradictions and unsupported facts.
- **Blind to:** subtle number and date changes, partly.

**4. AlignScore (is it backed by the reference?)**
- **Pipeline:**
  - A RoBERTa-large model trained for factual consistency reads (reference chunk, child sentence).
  - It outputs P(aligned), P(not stated) and P(contradicted).
  - Contradiction = P(contradicted). Addition = P(not stated). Omission = 1 − P(aligned) of each reference sentence, given the child.
- **Good at:** all three flags, especially omission.
- **Blind to:** subtle contradictions (AUROC about 0.66).

## Result in one line

AlignScore and the two NLI models are best and tied (mean AUROC 0.76–0.78). TF-IDF and SBERT lag behind (0.63–0.71), mostly because they cannot see contradictions.
