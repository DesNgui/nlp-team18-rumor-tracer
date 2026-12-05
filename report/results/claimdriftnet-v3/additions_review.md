# Training messages labelled as additions against the previous message

This inspection compares each retelling with its immediate predecessor. Each row identifies a representative candidate phrase, the saved Qwen claim containing it, and the reason for flagging it. These are working interpretations for team discussion. The dataset labels and review statuses are preserved.

| Training message | Candidate phrase | Extracted claim | Reading against the previous message |
|---|---|---|---|
| B_001_h1 | Driven by stronger overall economic performance | 1 | Makes economic growth a cause. The previous text says the two happened alongside each other. |
| B_002_h1 | companies must remain highly alert and strictly enforce all safety protocols | 4 | Assigns enforcement to companies. The previous text calls for vigilance and adherence in general. |
| A_003_h4 | workers hired through apps | 3 | Adds a definition of platform workers. |
| A_003_h5 | 0.96 deaths per 100,000 workers | 3 | Reintroduces a precise rate. The previous message says fewer than one. |
| B_003_h1 | record-low injury statistics across the board | 1 | Broadens the scope to all injury statistics. The previous text specifies which rates were record lows. |
| A_005_h4 | making it cheaper for businesses to hire staff | 2 | Adds an implication about hiring costs from a fall in unit labour costs. |
| A_016_h4 | external interference | 8 | Adds a description of the source of interference. Its origin is unspecified in the previous message. |
| A_017_h4 | a record number of requests | 3 | Adds a historical record. Exceeding the budget alone cannot establish one. |
| B_019_h4 | would harm competition in the industry | 2 | Supplies a purpose for the merger review. |
| A_028_h1 | Employers also conducted interviews | 5 | The previous message says interviews were secured. Conducting them is an additional event. |
| A_028_h2 | on the day | 5 | Adds timing. It may also be inferred from the description of the fair. |
| A_030_h5 | No clear new fact identified | — | The funding, 17 areas, sessions, services and waiting-time claim all have counterparts in the previous text. Review this message label. |
| A_037_h3 | can appear years after an early-life infection | 4 | Adds a specific delay before SSPE appears. |
| B_037_h3 | develops long after an infection | 4 | Adds a long delay. The wording also strengthens damage to destruction in claim 1. |
| A_040_h3 | this tilt gives Mars a cycle of seasons | 3 | Makes the causal link explicit. Its status as new information depends on whether implicit explanations count. |
| A_040_h4 | taking around 6-9 months each | 2 | Gives durations absent from the previous message. |
| B_040_h1 | This similarity means Mars also experiences distinct seasons | 3 | Makes the causal link explicit, as in A_040_h3. |
| A_041_h4 | This is due to a decrease | 2 | Turns accompanying labour figures into a cause. The change to the comparison period in claim 3 also merits separate contradiction review. |
| B_041_h3 | its highest level in four years | 1 | Adds elapsed time to “since October 2021.” Whether it follows depends on the date assumed for the current October. |
| B_047_h5 | prepare for and recover from | 1 | Specifies two uses of the funding where the previous message says “deal with.” This may be a paraphrase. |

All 19 candidate phrases are present in the extracted claims. Source-span checks across all 20 messages found only punctuation, whitespace and conjunctions outside those spans. This positive-only sample checks whether words survived extraction. It cannot establish whether each claim kept enough context to interpret the words, or measure extraction quality across the full dataset.
