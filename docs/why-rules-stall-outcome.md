# Why do rules for the language model stall near 73%?

**Answer: not because the search is weak. The model's answers have regularity that our short rules cannot express, and much of that behaviour is tied to the exact
prompt rather than to the task.** This is a diagnosis on 60 tasks already used, not a test. All numbers are `empirical`. [Plan](why-rules-stall-plan.md), written before
the first four checks; the fifth was added after seeing them.

| Check | Result | Reading |
|---|---|---|
| Planted rules of 3 or 4 steps, 27% of sequences disturbed | 23 of 24 found exactly, the other within 0.3 points | the search copes at this length |
| Four times the budget, 12 tasks | 77.8% to 77.9% | more of the same search does not help |
| Small neural network, same 12 tasks | rule 77.8%; network **83.7%** from the same 1,600 sequences, 87.1% from 4,000, **89.3%** from 9,600 | the rules miss real regularity |
| Same worked examples in another order, 60 tasks | the model agrees with its own earlier answers on **66%** (from 27% to 100% by task) | the behaviour depends heavily on the prompt |
| Weighted votes, 60 tasks (added afterwards) | rule 73.6%; see below | a weighted sum of evidence fits better than a short program |

With 9,600 sequences the network beats the rule on all 12 tasks. On 36 of the 60 tasks, the rule agrees with the model better than the model agrees with itself after
the examples are reordered.

## What kind of regularity is missing?

Each version scores all ten digits and answers with the highest. All were fitted on the 1,600 sequences the rules were chosen on.

| Form | Numbers per task | Agreement | Better / worse than the rule |
|---|---|---|---|
| short rule | a few steps | 73.6% | |
| each place has a weight, each digit has a weight | 144 | 73.9% | 28 / 22 |
| place weights differ by digit | 720 | 75.7% | 33 / 16 |
| any digit at any place may speak for any answer | 6,480 | **80.2%** | 45 / 10 |

So the answers look more like weighted evidence than like a crisp procedure. But the version that clearly wins is a table of thousands of numbers, not a small program.
In 18 tasks the model writes one digit and repeats it almost always; the gap to the rule is widest there (70.2% against 80.1%).

## What this means

- **A better guide or a bigger search for the same kind of rule is not worth building.** This also explains why the choice of guide moved results by under 2 points.
- **A richer language could gain accuracy, but at the cost of size.** And it would mostly describe what the model does with one particular prompt.
- **These tasks are a poor target for small faithful programs.** The model gives the intended answer only 55% of the time and changes its answers when the examples
  are reordered. Tasks it does reliably, in any order, are where a small program could exist.

## Limits

- The planted check covers rules of three and four steps only. The model might follow a longer rule the search cannot reach; "cannot express" means as chains of the
  lengths tried.
- The network and the largest budget were run on every fifth task. Those 12 are easier for the rule than average (77.8% against 73.6%).
- The network was still improving with more data, so 89.3% is not a ceiling.
- 66% self-agreement is over 200 sequences per task and two other orders. Between those two orders it is 73%.

## What follows

Choose tasks by stability first: keep only tasks where the model's answers survive reordering and replacing the worked examples, then ask whether a short rule
reaches them. That needs fresh tasks and its own criteria.

Files: `experiments/in_context_tasks/{question_model,diagnose_search,weighted_vote}.py`, `reference/benchmarks/language_model_stall/`.
