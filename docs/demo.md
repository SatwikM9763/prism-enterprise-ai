# Demo script

About three minutes. Everything on the page is made up, so it is safe to show.

## Before you start

1. Double-click `web/open-prism.command` and wait for the page to open. If PRISM was already open before an update, close its Terminal window first.
2. On **Policies**, remove anything you added, so the answers match this script.
3. Ask one question to load the model. PRISM unloads it after two minutes without a question, and loading it again takes a few extra seconds.

The times below are from one run on a 16 GB MacBook Air M4. Yours will vary.

## The demo

| Click | Say | Wait |
|---|---|---|
| **Ask** page | "Employees waste time searching long policies. PRISM answers from the policies only, and shows the sentence it used. It all runs on this laptop." | |
| **Can I claim a beer with dinner?** | "The policy never says beer. It says alcohol. PRISM searches by meaning, so it still finds the rule." | about 10 s |
| Under the answer, choose **Same words**, then **Meaning** | "Here is the difference. Searching for the same words misses the alcohol rule." | |
| **I paid ₹800 for a taxi with my corporate card...** | "Two policies disagree here. PRISM does not pick one. It shows both, so a person can decide." | about 20 s |
| **Is parking at the office free?** | "No policy covers this. PRISM says so instead of guessing." | about 10 s |
| **Receipts**, then **Dinner with a beer** | "The Mac reads the photo, the model finds the items, and plain code does the maths. It says to leave out the beer." | about 5 s |
| **Hotel in Pune** | "The policy does not say if Pune is a metro city, so PRISM asks for a person." | about 3 s |
| **Test results** | "I measured it. It is good at knowing when there is no answer. Getting every detail right is harder: 13 of 20 answers had every key fact in this test." | |

## To finish

"Two experiments did worse on new questions, so I did not keep them: a fine-tuned search model and a redesign of the answering steps. The data is made up and the tests are small, so the next step would be testing it on real documents."

## If something goes wrong

- **"Ollama is not running":** open the Ollama app and ask again.
- **An answer is slow:** keep talking about the closest sections, which appear straight away below it.
- **An answer is wrong:** say so, and point to the policy sentence under it. That is why PRISM always shows it.
- **The page does not open:** use the screenshots in the [README](../README.md).
