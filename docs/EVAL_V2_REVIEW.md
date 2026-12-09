# Eval v2 review: two independent models plus adjudication

Status: complete. **This is a model review, not a human review.** It is a stand-in the owner asked for
("review independently with two different models so that we have an equivalent of a human review").
Read the limits below before treating the ruler as ground truth.

## Method

1. The drafter was Claude Sonnet 5.5 (see `docs/EVAL_V2.md`).
2. Two reviewers from other model families judged every drafted item **blind**: they saw only the
   question, the proposed answer and the source documents, never the drafter's notes or each other's
   verdict. Reviewers: OpenAI `gpt-5.2` and Google `gemini-3.1-pro-preview`
   (`scripts/review_eval.py`, prompts in `src/memo/eval/review.py`).
3. An item is accepted or rejected automatically only if **both reviewers fully agree**. Anything else
   (different verdicts, two different fixes, or a parse failure) is adjudicated.
4. Each of the 41 disputed items was checked against the source documents and ruled
   keep / edit / demote (two-hop to one-hop) / drop. Rulings and reasons are data:
   `data/freshcorpus/eval_v2_review/adjudication.json`, applied by `scripts/apply_adjudication.py`
   with a before/after log in `changes.json`.

## What the reviewers said (131 items: 101 answerable, 30 unanswerable)

| reviewer | ok | fix | reject | unreadable |
|---|---|---|---|---|
| gpt-5.2 | 109 | 19 | 2 | 1 |
| gemini-3.1-pro-preview | 97 | 29 | 5 | 0 |

Raw verdict agreement 103/131 = 79%; Cohen's kappa on the three real verdicts
0.39 (n=130, excluding the one unreadable reply). A kappa of 0.39 is only fair agreement: 79% raw agreement is mostly
both saying "ok", and on the minority of items with problems the two models often disagreed about what
the problem was. That is why adjudication was needed, and why a single reviewer would have been a weak
substitute. Gemini is the stricter reviewer. Combined:
**90 accepted by both, 0 rejected by both, 41 adjudicated.**

## Adjudication of the 41 disputed items

keep 5, edit 25, demote to one-hop 4, drop 7.

- I **overruled a reviewer** in 5 cases (`ai:ans:4c61ef2e`, `ai:ans:c7e37cf3`, `epl:ans:3ab8f1cf`, `nvidia:ans:95e501a6`, `nvidia:una:22576581`); each reason is in the table below the line.
  A reviewer's objection is not a fact, so every ruling was checked against the documents; several
  reviewer rewrites were adopted only after the cited sentence was found (marked "verified").
- Three of my adopted rewrites then **failed the regression guard** (a question may not copy six
  consecutive words from a source document) and were reworded. The invariant did its job.

## Result

| | before | after |
|---|---|---|
| answerable | 101 | **99** (76 one-hop, 23 two-hop) |
| unanswerable | 30 | **25** |

Per topic (answerable / unanswerable): ai 24/6, cricket 19/5, epl 17/5, manutd 26/5, nvidia 13/4.

Four items were relabelled from two-hop to one-hop because one document alone answered them, which
means the "two-hop" label in the draft overstated how many questions truly need two documents.

## Limits (read these)

- **No human reviewed this set.** Both reviewers and the adjudicator are language models.
- **The adjudicator is Claude Sonnet 5.5, the same family as the drafter.** That is a correlated-error
  risk the two outside reviewers only partly offset. The mitigation is that every ruling is tied to a
  checkable sentence in the documents, not to model opinion, and that all of it is in the repo to be
  re-judged.
- **The 90 items both reviewers accepted were not independently re-read by me.** Two models agreeing
  means they share no complaint, not that the item is right.
- The set was written after the v1 results were known (`docs/EVAL_V2.md`).
- The five dropped unanswerable items were dropped conservatively: where the documents contain a
  supported negative ("a search began", "results are not included") I treated the item as answerable by
  a negative. That is a judgement call, and it shrinks the unanswerable set to 25.
- One kept unanswerable item (the September 2026 Nvidia board-decision question) has a false premise;
  that is a different kind of unanswerable from "the documents are silent", so abstention numbers on
  this set mix the two.
- Reviewer spend: $2.28 (ledger kind `evalreview`).

## Every change

| ruling | original question | original answer | new | why |
|---|---|---|---|---|
| edit | Who wrote the Google Cloud post announcing the availability of Gemini 4 Argon on 13 October 2026? | Michael Gerstenhaber, VP of Product Management for Gemini | A: Michael Gerstenhaber | answer carried a job title the question did not ask for (both reviewers) |
| edit | Which standards body's Post-Quantum Cryptography algorithms did the companies in the December 2026 joint statement urge organizations to migrate to? | National Institute of Standards and Technology (NIST) | Q: Which standards body's Post-Quantum Cryptography algorithms did the companies in the joint statement issued on 2 December 2026 urge organizations to migrate to? | two December 2026 joint statements exist; date added (gemini; verified in ai-09/ai-10) |
| edit | Who founded the Chinese AI startup Moonshot AI, maker of the Kimi assistant, in 2023? | Yang Zhilin, a former Google Brain researcher | A: Yang Zhilin | answer carried an unrequested biography (both reviewers) |
| edit | What was the valuation of Moonshot AI at the beginning of the funding round that Bloomberg reported was expected to close in July 2026? | $31.5 billion | Q: What was the valuation of Moonshot AI at the beginning of the funding round that an Investing.com article reported was expected to close in July 2026? | 'expected to close' is attributed to the Investing.com article, not to the Bloomberg report it cites (gemini; verified in ai-13) |
| demote | The company that launched Businesses in ChatGPT with a Business Hub in beta in November 2026 issued a joint statement with Anthropic on cryptography; by which half-year did these two companies say they would complete migration of their own systems to post-quantum cryptography? | The first half of 2027 | Q: To which half-year did OpenAI and Anthropic say, in their 5 December 2026 joint statement on cryptography, they were bringing forward the migration of their own systems?<br>hops 2→1 | the joint-statement clue identifies ai-10 alone, so it was never a two-document question (gemini; verified); relabelled one-hop |
| edit | By how many billions of parameters did Alibaba's Qwen4-Max backbone exceed the Kimi K3 model from the Beijing startup that reportedly moved its incorporation to mainland China? | About 400 billion parameters | Q: By how many billions of parameters did the Kimi K3 model from the Beijing startup that reportedly moved its incorporation to mainland China exceed the backbone of Alibaba's Qwen4-Max? | comparison was backwards: Qwen4-Max has 2.4T, Kimi K3 2.8T (both reviewers; verified in ai-11/ai-13) |
| drop | How many more languages does Google DeepMind's Gemma 4 open model family support than the number of languages covered by live translation in Google's Gemini 4 Live Translate (counting that model as supporting more than 70 languages)? | 70 | - | both quantities are lower bounds ('over 140', 'more than 70'), so no exact difference exists; not repairable without changing the question's meaning (both reviewers) |
| edit | How many months passed between the release of Moonshot AI's open-weights Kimi K3 model and the announcement of Google's Gemini 4 Neon model? | Four months | Q: About how many months passed between the release of Moonshot AI's open-weights Kimi K3 model (July 2026) and the announcement of Google's Gemini 4 Neon model?<br>A: About four months | the K3 date is given only as 'July 2026', so the gap is approximate (gpt) |
| edit | Which Sri Lankan bowler dismissed Virat Kohli lbw in his India ODI debut at Dambulla on 18 August 2008? | Nuwan Kulasekara | Q: Which bowler dismissed Virat Kohli lbw in his India ODI debut at Dambulla on 18 August 2008? | 'Sri Lankan' was not stated in the text (gemini) |
| edit | In the Test series that a RevSports report said carried no real threat to Gautam Gambhir's job security whatever the result, what was India's margin of victory in the Galle Test? | 165 runs | Q: What was India's margin of victory in the opening match of the Test series that a RevSports report said carried no real threat to Gautam Gambhir's job security whatever the result? | naming 'Galle' let a reader find the margin in cricket-03 without the RevSports document (gemini; verified) |
| edit | Which commentator whom Gautam Gambhir apparently targeted in his 1 December 2026 outburst after the drawn Christchurch Test was described by Willow Sports as having a Border-Gavaskar Trophy named partly after him? | Sunil Gavaskar | Q: Which commentator, whom Gautam Gambhir apparently targeted in his 1 December 2026 outburst after the drawn Christchurch Test, shares his surname with a trophy that Willow Sports noted India lost to Australia? | the documents never say a trophy is 'named partly after' him; the surname link is what they support (both reviewers; verified in cricket-01/07) |
| edit | In which Test series under head coach Gautam Gambhir did India lose all three matches at home, in the same country where Gambhir criticised commentators after a rain-affected draw in Christchurch on 1 December 2026? | The home series against New Zealand (0-3) | Q: Against which country did India lose all three matches of a home Test series under head coach Gautam Gambhir, which is also the country where Gambhir criticised commentators after a rain-affected draw in Christchurch on 1 December 2026?<br>A: New Zealand | original was self-contradictory ('at home, in the same country as Christchurch'); rewritten to ask for the opponent (gemini) |
| edit | Against which team did India play away, in the series that Cricinfo cites as one of Gautam Gambhir's only three World Test Championship series wins, and in which Test series in that country had India not lost since 2008 according to The Cricket News? | Sri Lanka | Q: According to The Cricket News, since what year had India gone unbeaten in Test series in the country where they recorded their only away World Test Championship series win under Gautam Gambhir, per Cricinfo?<br>A: 2008 | original was convoluted and its answer sat in one document; rewritten so Cricinfo gives the country and The Cricket News the year (gemini; verified) |
| drop | What did Mohammad Azharuddin actually say about Gambhir's comments regarding Gavaskar? |  | - | the cricket-05 headline reports Azharuddin's gist ('demeaning', BCCI would interfere), so the question is partly answerable (gemini) |
| edit | Which club, relegated with 37 points in 2015/16, was cited as the last team to go down with 36 or more points before the 2025/26 relegation fight, and which club did that same team's replacement at Arsenal's Emirates... no: which club drew 1-1 with Arsenal on 6 December 2026 and also was the club that, on the final day of 2025/26, hosted Everton in a survival battle? | Tottenham Hotspur | Q: Which team drew 1-1 on 6 December 2026 with the club that hosted Everton on the final day of the 2025/26 season?<br>A: Arsenal | original contained a visible self-correction ('... no:') and two questions in one; Tottenham hosted Everton (epl-01) and drew 1-1 with Arsenal (epl-06) (both reviewers; verified) |
| edit | Which club, promoted to the Premier League after the 2025/26 season, did Tottenham Hotspur beat at home in the league on the Monday before their 24 October 2026 win at Chelsea? | Coventry City | Q: Which club secured promotion to the Premier League alongside the team that Tottenham Hotspur beat at home on the Monday before their 24 October 2026 win at Chelsea, to be joined by the playoff winner?<br>A: Ipswich Town | the promotion clause was non-restrictive, so one document sufficed; rewrite needs epl-08 for Coventry and epl-03 for its fellow promotee (gemini; verified) |
| edit | Which English club, sitting top of the Premier League on 31 points after 14 matchweeks of 2026/27, kicked off its Champions League league phase with a 1-0 win at Napoli? | Arsenal | Q: Which team did the English club sitting top of the Premier League on 31 points after 14 matchweeks of 2026/27 beat 1-0 to kick off its Champions League league phase?<br>A: Napoli | either clue alone identified Arsenal; the rewrite needs both documents (gemini) |
| edit | If West Ham United beat Leeds United on the final day of 2025/26 and finish on one more point than they had before it, would that total exceed the Premier League record for most points by a relegated club in a 38-match season? | No, 39 points is below the record of 42 | Q: If West Ham United beat Leeds United on the final day of the 2025/26 season, would their points total exceed the Premier League record for most points by a relegated club in a 38-match season?<br>A: No, their total of 39 points would be below the record of 42. | 'one more point than they had' contradicted the 3 points a win earns (gemini; verified: 36+3=39, record 42) |
| edit | By how many points did Manchester United's tally on 6 December 2026 (19th place in the table) fall short of the 36 points that, per premierleague.com, have on average been enough to stay up in the Premier League since 1995/96? | 25 points | Q: By how many points did Manchester United's tally on 6 December 2026 (19th place in the table) fall short of the number of points that, per premierleague.com, have on average been enough to stay up in the Premier League since 1995/96? | stating '36' in the question removed the need for the premierleague.com document (gemini; verified) |
| drop | What was the final score of the Matchday 6 Champions League game between Arsenal and Real Madrid? |  | - | epl-09 gives the Matchday 6 schedule and states results are not included, i.e. the match 'has not yet been played' is a supported negative (gemini); conservative |
| edit | Which Manchester United player was reportedly dropped from the squad after criticising teammates following a 4-1 Champions League defeat at Como? | Bruno Fernandes | Q: Which Manchester United player was reportedly benched for the next game after his comments following a 4-1 Champions League defeat at Como? | the document says 'benched', not 'dropped from the squad' (gemini; verified) |
| edit | Until what year does Everton defender Jarrad Branthwaite's contract run, according to Sky Sports' November 2026 report? | Summer 2030 | A: 2030 | question asks for a year (both reviewers) |
| edit | How much did Manchester United pay for midfielder Carlos Baleba on 25 August after missing out on Elliott Anderson and Mateus Fernandes? | £70m | Q: According to the BBC, how much did Manchester United pay for midfielder Carlos Baleba on 25 August after missing out on Elliott Anderson and Mateus Fernandes? | ESPN reports the structure as 65m plus 5m add-ons, so the source must be named (both reviewers) |
| edit | Which Newcastle United player scored both goals in the 2-1 win over Manchester United in December 2026? | Harvey Barnes | Q: Which Newcastle United player scored both goals in the 2-1 win over Manchester United in late 2026? | the document dates the reaction (2 Dec), not the match itself (gemini; verified) |
| demote | How many minutes late did Manchester United's league game against Coventry City kick off, according to BBC Sport, in the match that followed the Newcastle defeat in which Harvey Barnes scored twice? | 95 minutes | Q: How many minutes late did Manchester United's 5 December 2026 league game versus Coventry City kick off, according to BBC Sport?<br>hops 2→1 | naming Coventry made manutd-10 sufficient; gemini's 'next match' rewrite would need an ordering the documents never state; relabelled one-hop |
| demote | Which Manchester United player, signed for £70m on 25 August, was reportedly acquired in a summer when the club chose not to pursue a left-back, a position where five different players were used with limited success? | Carlos Baleba | Q: Which Manchester United player did United pay 70m pounds for on 25 August?<br>hops 2→1 | the BBC document alone identifies the player (gpt); relabelled one-hop |
| edit | How many consecutive matches had the Manchester United manager who took charge after Michael Carrick's dismissal gone without a win by the time of the 2-1 defeat at Newcastle in December 2026? | 11 games | Q: By the time of their 2-1 defeat at Newcastle in late 2026, under the manager who replaced Michael Carrick, how many consecutive matches had Manchester United gone without a win? | the 11-game run belongs to the club, not the manager (gemini; verified in manutd-08) |
| edit | Which club did the midfielder whom Gary Neville said needs a more physical partner alongside Kobbie Mainoo join Manchester United from? | Aston Villa | Q: From which club did Manchester United sign the midfielder who Gary Neville said needs a more physical partner alongside Kobbie Mainoo? | grammar and stranded preposition; the answer (Aston Villa, via Tielemans) is supported (gemini) |
| demote | Which manager, who had won three of 15 matches before being dismissed as Manchester United head coach, left behind transfer plans for a January window in which Calvin Bassey was being monitored? | Michael Carrick | Q: Which manager left behind transfer plans for a January window in which Calvin Bassey was being monitored?<br>hops 2→1 | the 'three of 15' clause was non-restrictive, so manutd-03 suffices (gemini); relabelled one-hop |
| drop | Which Premier League club, whose head coach Alvaro Arbeloa called one of its defenders among the best in the world, did Manchester United's Mauricio Pochettino lose to 4-0 in his first league game in charge? | Liverpool | - | the question conflates Fulham (Arbeloa's club) with Liverpool (the 4-0 opponent); unsupported premise (both reviewers); no clean repair |
| drop | Who did Manchester United appoint as Jason Wilcox's permanent successor as director of football? |  | - | manutd-04 says United 'began a search for a successor', a supported negative to 'who was appointed' (gemini) |
| edit | What was the scoreline details (scorers) in Manchester United's 3-1 win over Coventry City? |  | Q: Who were the scorers in Manchester United's 3-1 win over Coventry City? | grammar only; verified the documents give the score but no scorers, so it stays unanswerable (gemini) |
| edit | On what date was the share price drop that preceded the securities class action against NVIDIA and Jensen Huang, in the same week NVIDIA announced Huang's resignation as CEO, recorded? | 9 November 2026 | Q: What was the date of the share price drop that preceded the securities class action filed against NVIDIA and Jensen Huang the same week the company announced his resignation as CEO? | dangling modifier removed (gemini) |
| edit | How many months after the start of 2026 did Jensen Huang acknowledge his affair with the former Megaspeed director, whom CNN identified in US travel records as Huang Le, continued until, per The Sling's opinion piece? | Until the start of 2026 (roughly zero months into the year) | Q: According to The Sling's opinion piece, until when did Jensen Huang acknowledge his affair with the former Megaspeed director, whom CNN identified in US travel records as Huang Le, continue?<br>A: The start of 2026 | 'how many months after the start of 2026' leaked the answer and produced a zero-month answer (both reviewers) |
| drop | What was the total dollar value of Megaspeed's chip purchases from Nvidia as established by any investigation? |  | - | nvidia-07 cites an analyst estimate of more than $4bn, which supports an answer unless the phrase 'established by any investigation' is read strictly; too soft (gpt) |
| drop | Which court or judge has been assigned to the Kistenmacher class action, and who was ultimately appointed lead plaintiff? |  | - | partly answerable: nvidia-10 names the court (N.D. Cal.), so the first half is answerable (gemini) |

## Overruled reviewer objections (kept as drafted)

- `ai:ans:4c61ef2e`: gpt's 'add the unit' is cosmetic; '1.2 billion' answers 'how many' unambiguously
- `ai:ans:c7e37cf3`: 22 Sep to 2 Dec is 71 days by ordinary date subtraction; gpt's inclusive-count objection is not a real ambiguity
- `epl:ans:3ab8f1cf`: gpt's rejection does not hold: Chelsea (Alonso) lost at home to Tottenham (epl-08), and Arsenal drew 1-1 with Tottenham on 6 Dec (epl-06)
- `nvidia:ans:95e501a6`: 4.5bn - 0.29bn = 4.21bn exactly; gpt's objection is about rounding that does not arise
- `nvidia:una:22576581`: false-premise question: the documents record no September board decision on a CEO, so it is unanswerable; gemini's concern is that it is a different kind of unanswerable, noted in the review doc
