# Questions and answers for the evaluation of PAMI Agent-AI

155 questions in natural language about pattern mining, with the right answers. They measure whether an agent, or a program written by a language model, finds exactly the patterns that a user asks for.

| Set | Questions | How they are written |
|---|---|---|
| `1-definitions` | 33 | define the patterns and state all thresholds by name |
| `2-everyday` | 45 complete, 22 incomplete | everyday language, without the names of patterns and thresholds |
| `3-new` | 44 complete, 11 incomplete | other databases and other wording: short notes, expert terms, typing errors, longer stories, and four questions in Japanese |

An **incomplete** question leaves out a threshold. It has no right answer; the right reaction is to ask for the threshold, or to propose one and wait for approval.

## Files
- `questions.jsonl`: one question per line, with its database, the kind of pattern, the thresholds and the file of the answer.
- `answers/`: the right patterns of the 122 complete questions, one per line: the items separated by tabs, a colon, and the value (support, periodic support, utility or expected support).
- `databases/`: the 24 databases, compressed with gzip.
- `check.py`: compares patterns with an answer, or solves the questions again.

```bash
python evaluation/check.py new01-frequent-orders patterns.txt
python evaluation/check.py --solve
```

## Where the answers come from
The answers were computed from the definitions by the exact checker of `PAMI.agent`. `check.py --solve` finds them again with the algorithms of PAMI, which share no mining code with the checker.

## Who wrote the questions
All questions were written by Claude, an AI assistant that also helped to develop PAMI Agent-AI, at the request of the authors, and not by independent users. The questions of `2-everyday` and `3-new` were fixed before any model was run on them. Those of `3-new` were written after the results of the other two sets were known and after a first correction of the agent, but before the corrected agent was run on them. The checksum of the file with the 55 new questions was recorded at 14:17 JST on 29 December 2026: `643975b4ee33d365cd9a4f3dd9e148e96bd42e40f6079e8754ccc0c9294febd2`.

## Data
- `retail` and `orders`: transactions 1 to 5,000 and 20,001 to 25,000 of Retail, the receipts of a Belgian supermarket (Brijs et al., 1999).
- `T10I4` and `loans`: transactions 1 to 5,000 and 50,001 to 55,000 of T10I4D100K, a synthetic database.
- `mushroom`: the first 2,000 rows of Mushroom (UCI Machine Learning Repository).
- `air`: 1,846 hours of air pollution (PM2.5) at 40 sensors in Japan. The sensors have numbers in place of their locations.

The timestamps, utilities and probabilities were added at random with fixed seeds, and the stories of the questions (orders, loans, points) are invented.

## Add your own questions
Questions from people who do not know the agent are especially welcome. Please write them **before** you look at the questions in this folder, in your own words, and say for each one:
1. the question, as you would ask a colleague;
2. the database, and what its lines and items mean;
3. the kind of pattern and the thresholds that you had in mind, so that the right answer can be computed.

Open an [issue](https://github.com/UdayLab/PAMI/issues) or a pull request with them.
