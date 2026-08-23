# Prompt provenance

`coh_detailed.txt`, `con_detailed.txt`, `flu_detailed.txt` and `rel_detailed.txt`
are the SummEval evaluation prompts released by the authors of **G-Eval**
(Liu et al., 2023, *G-Eval: NLG Evaluation using GPT-4 with Better Human
Alignment*), taken from their reference implementation at
`github.com/nlpyang/geval` (`prompts/summeval/`).

They are vendored unmodified and on purpose. A judge study that paraphrases the
prompt it claims to be evaluating is measuring the paraphrase. Any prompt this
project writes itself lives in a separate file with its own version string, so
"published G-Eval" and "our variant" can never be confused in a results table.
