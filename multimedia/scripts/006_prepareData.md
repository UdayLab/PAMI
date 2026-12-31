# Prepare your data

135 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome to PAMI. Prepare your data. |  |
| In a text file, each line is one transaction. Its items are separated by a tab, or by another sign, such as a comma. | `bread,milk,butter`<br>`bread,milk` <br> `milk,cereal` |
| For patterns over time, the time comes first. It is a whole number that starts at one, not a date. | `1,bread,milk`<br>`2,bread` <br> `4,bread,milk` |
| For utilities, such as profits, I write the items, a colon, the total, another colon, and the value of each item. | `bread,milk`<br>`:`<br>`5`<br>`:`<br>`2,3` <br> `bread,jam:7:2,5` |
| There are four rules. An item occurs only once in a line. Empty lines are skipped. Times are whole numbers. And values stand in the same order as the items. | `# Four rules`<br>`- An item occurs once in a line`<br>`- Empty lines are skipped, with a warning`<br>`- Times are whole numbers from 1`<br>`- Values follow the order of the items` |
| You have an ordinary table with a header? Add it in the browser. PAMI shows you how it would turn the table into a database, and you decide. | `# An ordinary table`<br>`- Add it in the browser: python -m PAMI.gui`<br>`- Look at the proposed steps, and approve them` |
| Thank you for watching. |  |
