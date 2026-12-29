# 🎓 Learn and teach with PAMI Agent-AI

**You will** take a lesson, answer questions, and make questions from your own PDF.
**You need** [PAMI](setup.md). The lessons and quizzes on the five topics need no language model.

![A lesson in the browser: the tree of FP-growth, with the buttons Back and Next](images/lesson.png)

## Take a lesson

Start `python -m PAMI.gui` and click **Learn**, or simply write to the model:

> Teach me periodic patterns.

| Topic | Algorithms that you see step by step |
|---|---|
| Frequent patterns | FP-growth, Apriori, ECLAT |
| Closed and maximal patterns | from the frequent patterns to the two short lists; run with CHARM |
| Periodic-frequent patterns | PFP-growth++ |
| High-utility patterns | EFIM |
| Sequential patterns | PrefixSpan |

Every lesson has the same order: why it matters, the words, the data, every step of the algorithm, the run with PAMI, and what the result means. There are three levels: *beginner*, *intermediate* and *advanced*, which adds proofs.

You can use a small dataset of your own instead of the example. The lesson then takes its first 20 transactions.

!!! success "The tables are computed, not written by a language model"

    PAMI computes every step, runs the real algorithm on the same data, and compares the two results. The lesson tells you whether they agree.

## Answer questions

Click **Test yourself** at the end of a lesson, or write:

> Give me 10 questions on frequent patterns: multiple choice, fill in the blank and matching.

![A quiz in the browser with several kinds of questions](images/quiz.png)

| Format | Name in the terminal |
|---|---|
| Multiple choice, one or several answers | `choice`, `choices` |
| True or false | `truefalse` |
| Fill in the blank | `blank` |
| Match the following | `match` |
| Put in order | `order` |
| Calculate | `number` |
| Short answer | `short` |
| Question and answer | `open` |

PAMI marks the answers and explains each one. You compare an open answer with a model answer yourself. **Progress** shows what to practise next. It is kept on your computer, and you can delete it there.

## Use your own PDF, Word file or slides

Click **Add file** and choose your document. Then ask:

> Make 5 questions of different kinds from chapter 2.

> What does this paper say about the periodicity?

PAMI reads PDF, Word (docx), PowerPoint (pptx), LibreOffice (odt, odp), EPUB, HTML, Markdown, LaTeX, RTF, notebooks and text files. For PDF files it needs the free package `pypdf`, and asks before it installs it.

!!! info "What happens with my document?"

    The language model is **not trained** with it. It searches the document and reads the passages that fit your question, so that it can name the page. PAMI accepts a question on your document only if the sentence that it quotes really stands there. The model still writes the question and the answer, so read them before you use them in class.

    A model on another computer receives these passages. PAMI asks you for this permission separately. A scanned PDF holds pictures and no text: use a program for text recognition (OCR) first.

## For teachers

**Save as** writes a lesson as a Word handout, a web page, a notebook or Markdown. It writes a quiz with the solutions in a separate file, or as a GIFT file, which Moodle imports.

```bash
python -m PAMI.agent --teach periodic --level advanced --save lesson.docx
python -m PAMI.agent --quiz frequent --questions 10 --formats choice,blank,match --save quiz.docx
python -m PAMI.agent --quiz utility --questions 20 --save quiz.gift
```

In Python:

```python
from PAMI.agent import quiz, teach

teach("frequent", algorithm="Apriori").save("lesson.docx")
test = quiz("sequential", questions=10, formats=["choice", "number"], seed=1)
test.save("quiz.docx")
test.save("solutions.docx", solutions=True)
```

The same `seed` gives the same questions, and another one gives a new sheet with other numbers.

## In the terminal

`python -m PAMI.chat` has the same lessons: `/learn periodic`, `/quiz frequent 5 choice,match`, `/add book.pdf`, `/progress` and `/export Q1 quiz.docx`.

**Next:** [how to ask](ask.md), or [privacy, cost and trust](trust.md).
