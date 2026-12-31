# Which pattern do I need?

110 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome to PAMI. Which pattern do I need? |  |
| Do not start with an algorithm. Start with your question. |  |
| What occurs together often? Use frequent patterns. If common items disturb you, use correlated patterns. If you want fewer results, use closed or maximal patterns. | `# What occurs together?`<br>`- Often together:   FPGrowth`<br>`- Belong together:  CoMine`<br>`- Fewer results:    CHARM, MaxFPGrowth` |
| What returns regularly? Use periodic-frequent patterns. What occurs in neighbouring places? Use geo-referenced patterns. What follows what? Use sequential patterns. | `# When, and where?`<br>`- Regularly:         PFPGrowth`<br>`- In nearby places:  SpatialECLAT`<br>`- In an order:       PrefixSpan` |
| What earns the most? Use high-utility patterns. Which structures occur in many graphs? Use frequent subgraphs. | `# And more`<br>`- Most profit:       EFIM`<br>`- In graphs:         GSpan` |
| If you are not sure, ask in the chat. Describe what you want to know, and it proposes a kind of pattern, with its reasons. | `python -m PAMI.chat purchases.csv` |
| Thank you for watching. |  |
