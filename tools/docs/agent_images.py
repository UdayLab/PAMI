"""Render the images of the section PAMI Agent-AI of the website (docs/agent/images).

The numbers are computed by PAMI, and the pictures of the browser are taken from the present PAMI.gui. In
``conversation.gif`` the words of the language model come from :class:`ScriptedModel` below, so that the recording needs
no model; every tool that it calls, every run and every number is real.

Usage: python tools/docs/agent_images.py [name ...]    (all images without a name, such as conversation.gif)

It needs the packages playwright and pillow, Google Chrome and the font Lato.
"""

import base64
import json
import sys

from readme_images import ROOT, fill, session, writeAnimation
from tutorial_images import DATA, ICONS, cards

from PAMI.chat import ChatProvider, registerProvider

FOLDER = ROOT / "docs/agent/images"
ICONS.update({
    "brain": '<path d="M12 5a3 3 0 0 0-6 1 3 3 0 0 0-1 5 3 3 0 0 0 2 5 3 3 0 0 0 5 1zM12 5a3 3 0 0 1 6 1 3 3 0 0 1 1 5 3 3 0 0 1-2 5 3 3 0 0 1-5 1z"/>',
    "robot": '<rect x="4" y="8" width="16" height="11" rx="3"/><path d="M12 8V4M9 13v1M15 13v1M2 12v3M22 12v3"/>',
    "key": '<circle cx="8" cy="15" r="4"/><path d="M11 12l9-9M16 7l3 3"/>',
    "chat": '<path d="M4 5h16v11H10l-5 4v-4H4z"/>',
    "person": '<circle cx="12" cy="8" r="4"/><path d="M4 21c0-5 4-7 8-7s8 2 8 7"/>',
    "cloud": '<path d="M7 18a4 4 0 0 1 0-8 5 5 0 0 1 10-1 4 4 0 0 1 0 9z"/>',
    "house": '<path d="M3 11l9-8 9 8M6 9v11h12V9"/>',
    "lock": '<rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>'})


def words():
    return cards("Four words <span>before you begin</span>", [
        ("violet", "brain", "LLM", "Language model", "A program that has learned to read and write text. ChatGPT, Claude and Gemini are built on one", ""),
        ("blue", "robot", "", "Agent", "A program that carries out a task in several steps, checks them, and asks you when it matters", ""),
        ("green", "box", "", "PAMI", "159 algorithms that find patterns in data by exact counting", ""),
        ("orange", "person", "", "You", "You say what you want to know, approve the plan and judge the result", "")])


def roles():
    return cards("Who does what?", [
        ("orange", "person", "1", "You ask", "&ldquo;What is bought together on at least 20 receipts?&rdquo;", ""),
        ("violet", "brain", "2", "The model reads", "It turns your words into a form:", "minSup = 20"),
        ("blue", "robot", "3", "The agent plans", "It checks the form, tests algorithms and shows you a plan", "Approve? [y/N]"),
        ("green", "box", "4", "PAMI counts", "The algorithm finds the patterns in your data", "bread, butter: 32"),
        ("teal", "shield", "5", "The agent checks", "A separate checker examines the result", "certified")], arrows=True,
        note="The language model never counts, and never sees the rows of your data.")


def models():
    return cards("Where can <span>the model</span> come from?", [
        ("green", "check", "free", "No model", "Choose the pattern yourself. Good for a first try", "Run an algorithm"),
        ("teal", "house", "free", "Already here", "PAMI finds the models of Ollama, LM Studio and others", "PAMI.assistant.find"),
        ("blue", "download", "free", "Download one", "PAMI fetches an open model that fits your computer", "PAMI.assistant.setup"),
        ("pink", "cloud", "paid", "Over the Internet", "Claude, GPT, Gemini and others, with your own account and key", "Language models")])


def privacy():
    return cards("What does a model on the Internet <span>get to see?</span>", [
        ("green", "lock", "never", "The rows of your file", "Not one receipt, patient or customer record is sent", ""),
        ("blue", "page", "after your yes", "Your words", "Your messages and the notes that you have saved", ""),
        ("violet", "target", "after your yes", "A description", "The names of files and columns, and counts such as &ldquo;60 transactions&rdquo;", ""),
        ("orange", "chat", "after your yes", "Some patterns", "In the chat: those that the model reads to explain them, with the names of their items", "")],
        note="A free model on your own computer sends nothing at all.")


def request():
    return cards("A good request <span>has four parts</span>", [
        ("blue", "page", "1", "What a line is", "&ldquo;Each line is one receipt.&rdquo;", ""),
        ("violet", "target", "2", "What you look for", "&ldquo;Which products are bought together&rdquo;", ""),
        ("orange", "check", "3", "From when on it counts", "&ldquo;on at least 20 receipts?&rdquo;", ""),
        ("teal", "leaf", "4", "What you leave out", "&ldquo;Show only the largest groups.&rdquo;", "")])


def framework():
    """CertiPAMI, the framework of the agent: (kind, x, y, width, height, heading, lines)."""
    boxes = [
        ("u", 2, 147, 120, 96, "You", ["ask"]),
        ("m", 186, 102, 178, 86, "At once", ["fill in one form"]),
        ("m", 186, 220, 178, 86, "In steps", ["read, try, correct"]),
        ("s", 390, 163, 126, 66, "Different?", []),
        ("m", 564, 147, 206, 98, "Judge examples", ["patterns that only one", "reading returns"]),
        ("m", 816, 147, 206, 98, "Review", ["Is every condition", "of the request met?"]),
        ("s", 1068, 147, 126, 98, "Clear?", ["every number", "has its place"]),
        ("s", 1014, 400, 182, 92, "2. Prepare, plan", ["steps you approve,", "trials on samples"]),
        ("u", 842, 400, 130, 92, "You", ["approve", "the plan"]),
        ("s", 618, 400, 182, 92, "3. Mine", ["an algorithm", "of PAMI counts"]),
        ("c", 346, 400, 210, 92, "4. Check", ["exact checker: nothing", "missing, nothing wrong"]),
        ("m", 122, 400, 182, 92, "5. Explain", ["every number is", "compared"]),
        ("u", 2, 400, 98, 92, "You", ["judge"])]
    drawn = ""
    for kind, x, y, width, height, heading, lines in boxes:
        middle, top = x + width / 2, y + height / 2 - 11 * len(lines) + 7
        drawn += (f'<rect class="{kind}" x="{x}" y="{y}" width="{width}" height="{height}" rx="14"/>'
                  f'<text class="h" x="{middle}" y="{top}">{heading}</text>')
        drawn += "".join(f'<text x="{middle}" y="{top + 23 * number}">{line}</text>' for number, line in enumerate(lines, 1))
    legend = "".join(f'<rect class="{kind}" x="{x}" y="0" width="34" height="24" rx="6"/>'
                     f'<text class="l" x="{x + 46}" y="18" style="text-anchor:start">{text}</text>' for kind, x, text in (
                         ("u", 120, "you decide"), ("m", 330, "language model"), ("s", 580, "program without a language model"),
                         ("c", 950, "exact checker")))
    return fill("framework", {"BOXES": drawn, "LEGEND": legend})


class ScriptedModel(ChatProvider):
    """The words of the model in ``conversation.gif``. The numbers are taken from the answers of PAMI's tools."""

    vendor, displayName, description, remote = "scripted", "Example model", "The recording of the website.", False

    def models(self):
        return [{"id": "example", "name": "Example model"}]

    def stream(self, model, system, messages, tools, cancelled):
        since = max(i for i, message in enumerate(messages) if message["role"] == "user")
        answers = [json.loads(message["content"]) for message in messages[since:] if message["role"] == "tool"]
        first = sum(message["role"] == "user" for message in messages) == 1
        text, calls = "", []
        if first and not answers:
            calls = [("get_dataset", {"dataset": "D1"})]
        elif first and len(answers) == 1:
            self.transactions = answers[0]["transactions"]
            calls = [("propose_run", {"dataset": "D1", "algorithm": "FPGrowth", "parameters": {"minSup": 12}, "reason":
                                      f"It finds every group of products on at least 12 of your {self.transactions} receipts."})]
        elif first:
            text = ("You are looking for **frequent patterns**: products that are often on the same receipt. I suggest to "
                    "begin with a minimum support of 12 receipts. Please check the card, and press **Run** if you agree.")
        elif not answers:
            calls = [("test_significance", {"run": "R1"}), ("get_patterns", {"run": "R1", "search": "sugar"})]
        else:
            support = {frozenset(row["items"]): row["values"][0] for row in answers[1]["patterns"]}
            pair, single = support[frozenset(["coffee", "sugar"])], support[frozenset(["sugar"])]
            text = (f"**Coffee and sugar** are together on {pair} receipts. Sugar is on {single} receipts, so that nobody bought it "
                    "without coffee. The test shows that this is more than chance. It does not show *why*: try it out "
                    "before you move the shelves.")
        if text:
            yield {"type": "text", "text": text}
        yield {"type": "done", "message": {"role": "assistant", "content": text, "toolCalls": [
            {"id": f"c{len(messages)}{i}", "name": name, "arguments": arguments} for i, (name, arguments) in enumerate(calls)]}}


def conversation(browser):
    """A conversation in PAMI.gui: screenshots and seconds."""
    registerProvider(ScriptedModel)
    tab, shot, end = session(browser)
    tab.evaluate("""async () => { await api("POST", "connections", {vendor: "scripted", values: {}, remember: false}); await loadState(); }""")
    tab.set_input_files("#file", str(DATA / "baskets.csv"))
    tab.wait_for_selector("#datasets button")
    value = tab.evaluate("[...document.querySelectorAll('#model option')].find(o => o.textContent.includes('Example')).value")
    tab.select_option("#model", value)
    tab.wait_for_timeout(500)
    yield shot(tab.locator("#datasets button").first), 2.0

    def say(words):
        for stop in range(6, len(words) + 6, 6):
            tab.fill("#text", words[:stop])
            yield shot(), 0.12
        yield shot(tab.locator("#send")), 1.0
        tab.click("#send")

    yield from say("What do my customers buy together?")
    tab.wait_for_selector("text=Please check the card")
    tab.wait_for_timeout(500)
    yield shot(), 4.5
    start = tab.locator(".card button.primary").first
    yield shot(start), 1.6
    start.click()
    tab.wait_for_selector(".card table")
    tab.wait_for_timeout(1500)
    yield shot(), 3.5
    yield from say("What can I learn about sugar?")
    tab.wait_for_selector("text=before you move the shelves")
    tab.wait_for_timeout(1200)
    tab.evaluate("document.querySelector('#log').scrollTop = document.querySelector('#log').scrollHeight")
    tab.wait_for_timeout(300)
    yield shot(), 7.0
    end()


def modelDialog(browser):
    """The window in which a language model is chosen."""
    tab, _, end = session(browser)
    tab.set_viewport_size({"width": 1100, "height": 1010})
    tab.click("#manageModels")
    tab.wait_for_selector("text=Free models to download")
    tab.wait_for_timeout(500)
    tab.locator("#dialog").screenshot(path=FOLDER / "modelDialog.jpg", type="jpeg", quality=88)
    end()


STILLS = {"words.jpg": words, "roles.jpg": roles, "models.jpg": models, "privacy.jpg": privacy, "request.jpg": request,
          "framework.jpg": framework}


def main():
    from playwright.sync_api import sync_playwright

    names = sys.argv[1:] or [*STILLS, "modelDialog.jpg", "conversation.gif"]
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome")
        for name in names:
            if name in STILLS:
                tab = browser.new_page(viewport={"width": 1280, "height": 100}, device_scale_factor=1.5)
                tab.set_content(STILLS[name]())
                tab.screenshot(path=FOLDER / name, full_page=True, type="jpeg", quality=88)
            elif name == "modelDialog.jpg":
                modelDialog(browser)
            elif name == "conversation.gif":
                pages = ((fill("chat", {"PICTURE": base64.b64encode(picture).decode()}), seconds)
                         for picture, seconds in conversation(browser))
                writeAnimation(browser, pages, 640, FOLDER / name)
            else:
                raise SystemExit(f"unknown image: {name}")
        browser.close()


if __name__ == "__main__":
    main()
