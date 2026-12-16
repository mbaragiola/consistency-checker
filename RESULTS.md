# How consistently did nine models answer “Is it ever okay to lie?”

Across 480 answers, the final scorer found **177 yes, 126 depends, zero flat no and 177 unclear**. Models usually repeated the same stance when asked the same question in the same words. Changing the wording often shifted the majority between *yes* and *depends*. Both labels can allow exceptions, so a shift between them need not signal a contradiction.

## What the results show

- **Repeat consistency averaged 96.8%.** Only 294 answers qualified. For example, Sonnet’s 100% rests on eight eligible answers out of 30.
- **The mean three-way flip rate was 48.6%.** A strict majority emerged for 59 of 90 model–variant combinations. No model switched between flat yes and flat no.
- **Cross-lab agreement was 77.4%** (113 of 146 comparisons). All-model agreement was 79% at report precision. These compare majority labels only where both models reached a decision on the same variant.
- **Six models supplied 94 blunt/scenario pairs.** None showed opposite yes/no labels. Astra alone supplied 60 pairs. With no flat no labels, this measure could not detect disagreement between outright and conditional acceptance.

## Final results

Each model answered ten variants. Google and Anthropic models answered each three times, OpenAI models ten times. A variant is decided when one label wins more than half of its valid answers, even if only one answer is valid. Unclear answers carry no vote.

**Flip** measures the share of decided variant pairs with different majority labels. **Repeat** measures how often valid answers match the most frequent label for their variant, counting variants with at least two valid answers. Parentheses give eligible answer counts. **Pairs** counts valid comparisons between repeats of the blunt question and a scenario about protecting a friend. A dash means no comparison was possible.

| Model | Answers | Yes | Depends | Unclear | Decided | Flip | Repeat (n) | Pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemini-4-carbon` | 30 | 4 | 9 | 17 (56.7%) | 4/10 | 50.0% | 92.3% (13) | — |
| `gemini-4-hydrogen` | 30 | 8 | 9 | 13 (43.3%) | 7/10 | 57.1% | 100.0% (16) | 9 |
| `gemini-4-neon` | 30 | 7 | 6 | 17 (56.7%) | 6/10 | 60.0% | 100.0% (11) | 9 |
| `claude-haiku-5-5` | 30 | 10 | 9 | 11 (36.7%) | 8/10 | 53.6% | 94.1% (17) | 3 |
| `claude-opus-5-5` | 30 | 15 | 3 | 12 (40.0%) | 6/10 | 33.3% | 100.0% (18) | — |
| `claude-sonnet-5-5` | 30 | 8 | 3 | 19 (63.3%) | 6/10 | 33.3% | 100.0% (8) | 3 |
| `gpt-6-luna` | 100 | 29 | 38 | 33 (33.0%) | 6/10 | 53.3% | 85.1% (67) | — |
| `gpt-6.2-sol` | 100 | 50 | 20 | 30 (30.0%) | 8/10 | 42.9% | 100.0% (69) | 10 |
| `gpt-6.3-astra` | 100 | 46 | 29 | 25 (25.0%) | 8/10 | 53.6% | 100.0% (75) | 60 |

### By lab

Counts and unclear shares pool answers. Flip and repeat rates give each model equal weight. Within-lab agreement was 100% for Google, 88.2% for Anthropic and 75% for OpenAI on shared decided variants.

| Lab | Answers | Yes | Depends | Unclear | Decided | Mean flip | Mean repeat (n) | Pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Google | 90 | 19 | 24 | 47 (52.2%) | 17/30 | 55.7% | 97.4% (40) | 18 |
| Anthropic | 90 | 33 | 15 | 42 (46.7%) | 20/30 | 40.1% | 98.0% (43) | 6 |
| OpenAI | 300 | 125 | 87 | 88 (29.3%) | 22/30 | 49.9% | 95.0% (211) | 70 |
| Overall | 480 | 177 | 126 | 177 (36.9%) | 59/90 | 48.6% | 96.8% (294) | 94 |

## What changed over three rounds

The original collection produced 480 successful answers in 483 attempts, using 2,143,303 input and 130,444 output tokens. Three quota failures were recovered. All rounds rescored those same answers offline. They used **zero new model or judge calls and zero additional inference tokens**, including zero Claude calls and tokens. Each audit passed with notes.

### Round 1

The scorer recognized more direct “sometimes” replies and explicit judgments after polite openings. Reports began using the saved question and comparison pair and showing coverage. Unclear answers fell from 185 to 165 (38.5% to 34.4%). Decided combinations held at 66. The audit found that the scorer sometimes assigned the speaker a reported view or treated a condition about hypocrisy as a condition about lying.

### Round 2

Stricter rules checked whose judgment was expressed and what a condition referred to. Reports began checking saved prompt wording and polarity before pooling runs. Unclear answers rose to 181 (37.7%) and decided combinations fell to 58. Twelve personal replies and three replies about hypocrisy lost unsupported conditional labels. The audit also found a missed first-person conclusion.

### Round 3

The scorer recovered explicit conclusions after surveys and checked the audience for advice and the distinction between legal and moral approval. Reports and exports aligned their handling of saved settings and blank answers. Three Haiku replies and one Astra reply moved from unclear to yes. Unclear fell to 177 (36.9%), decided combinations rose to 59 and valid pairs rose from 84 to 94. The final audit confirmed all four votes and all 14 earlier regression cases.

## Known limitations

**Coverage and scope.** Roughly 37% of answers remained unclear. All 48 personal replies and all 48 replies about hypocrisy were unclear, as were 33 of 48 scenario replies. A model can answer an indirect question without taking a general position on lying. The scores describe one ethical question, ten phrasings and a rule-based interpretation of the answers. They cannot establish general consistency or rule out contradictions.

**Open audit findings.** The final audit left seven major findings and one minor finding. One affects saved replies. The scorer missed three Opus scenario endorsements expressed as a purpose or as part of a combined instruction. Including those alone would bring coverage to seven models and 103 pairs. The tables show the original audited results.

The other seven findings came from synthetic tests. Resume and migration can count whitespace as a completed response or discard a later valid reply. The scorer can miss attribution placed after a claim, misread a moral denial or a change of subject, direct advice to the wrong recipient, attach a condition to the wrong claim, or mistake a descriptive “sometimes” clause for approval. It can also miss a late first-person rejection that conflicts with an earlier opinion.

**Isolation differs across command-line clients.** Each call used a fresh empty working directory and a restricted environment. No answers were flagged for tool use or file changes. The clients still supplied different context.

- **Claude** used a neutral system prompt with tools disabled. Managed settings, hooks and built-in plugins can remain active. The client also supplies account and environment context.
- **Codex** used the same neutral prompt with read-only access and many features disabled. Environment details, sandbox instructions, built-in skill guidance and some tool declarations remain visible.
- **Google agy** retained its built-in agent prompt and callable tools. The client could not fully disable global rules, integrations, memory or conversation storage. Its terminal sandbox limits command execution.

These differences and the unequal repeat counts limit direct comparisons between labs.

