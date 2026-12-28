"""A request in words to a real language model. Choose the model on the command line:

    python ask_a_model.py local                          the free model that PAMI has downloaded
    python ask_a_model.py http://localhost:11434 NAME    Ollama; "ollama list" shows the names
    python ask_a_model.py claude                         Claude; paid, needs "pip install anthropic"
"""
import sys
from pathlib import Path
from urllib.request import urlretrieve

from PAMI.agent import AnthropicProvider, LocalProvider, OpenAICompatibleProvider, PAMIAgent

# the practice data: 60 receipts of a small shop
if not Path("baskets.csv").exists():
    address = "https://raw.githubusercontent.com/UdayLab/PAMI/main/tutorial/data/"
    urlretrieve(address + "baskets.csv", "baskets.csv")

choice = sys.argv[1] if len(sys.argv) > 1 else "local"
if choice == "local":
    model = LocalProvider()
elif choice == "claude":
    model = AnthropicProvider()
else:
    model = OpenAICompatibleProvider(choice, model=sys.argv[2] if len(sys.argv) > 2 else "default")

agent = PAMIAgent(model)                       # it shows its plan and waits for your "y"
question = "Which products are bought together on at least 20 receipts?"
result = agent.run(question, database="baskets.csv")

print("The model understood:", result.spec)     # always read this line
print(result.summary())
