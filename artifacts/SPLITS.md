# Data splits

**Dataset:** `Salesforce/wikitext` / `wikitext-103-raw-v1` (version 0.0.0).
**Tokeniser:** `gpt2` (vocab 50,257), no special tokens added.
**Packing:** the token stream of each split is cut into non-overlapping blocks of 1024 tokens
(the < 1024-token tail of each 50,000-line packing batch is dropped; see table).

## Splits
The **official WikiText-103 train / validation / test splits are used unchanged.** They are split by
article (Merity et al., 2016), so no article appears in more than one split. No re-splitting or shuffling is done.

| split | raw rows | non-empty rows | tokens | unique tokens | blocks | tokens dropped in packing |
|---|---|---|---|---|---|---|
| train | 1,801,350 | 1,165,029 | 117,920,140 | 46,887 | 115,146 | 10,636 |
| validation | 3,760 | 2,461 | 247,289 | 18,269 | 241 | 505 |
| test | 4,358 | 2,891 | 283,287 | 19,036 | 276 | 663 |

## Usage protocol
- **train**: unigram statistics (Zipf analysis, any frequency-based method) and any data-dependent fitting.
- **validation**: all analysis and hyper-parameter sweeps (including the sweep-confirmation step).
- **test**: final headline numbers only, run once after all sweep values are frozen.

## Integrity
SHA-256 of each split's int32 token stream is stored in `splits.json`. If it changes, the data or tokeniser changed.
