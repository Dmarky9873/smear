# Shmir evolution

This branch keeps the experimental policy and simulator separate from the live game. The default branch schedules GitHub Actions with a pinned revision. The [history branch](https://github.com/Dmarky9873/smear/tree/shmir-history) contains synthetic results, model checkpoints and runner status. The [workflow](https://github.com/Dmarky9873/smear/actions/workflows/shmir-evolution.yml) publishes each completed generation in one push. Nothing here promotes a winner to live tables.

## What changes

An eight-unit neural network scores the public scoreboard and the next dealer order. Its inputs and output preserve monotonicity in a player's score. An independent bidding network estimates how plausible observed bids would be under hypothetical hands. The latter stays frozen during evolution. V3 also remembers each seat's public actions for a match, reasons over future hands near 21, balances samples of missing cards and adapts its search budget. Four-player teams have a separate bidding and play policy. Unsupported layouts use V2.

The first six generations began from a model trained on 1,296 simulated matches. No human hand histories are needed. Each generation compares the current network and two pairs of mirrored mutations. Each plays 42 matches across three layouts against the original network, the parent and V2. Originally, selection averaged three layout win rates, with no credit for draws. The parent survived ties. This fast screen evaluated the network directly with eight samples per decision.

The selected policy then plays the full V3 search against **two** copies of Shmir V2, the non-neural bot from the live game. It uses each seat once per deal sequence, with a separate random stream for decisions. The fixed test uses seeds 8700000–8700015. With one seat against two copies, the equal-strength reference is one third in the absence of draws. Each scheduled generation g draws selection seeds beginning at 56000000 + 100g and eight fresh evaluation seeds 50 places later. The full test results never affect selection. V2 also appears in the separate reduced-budget selection pool, so these are new deals against a familiar opponent. Generations 0 through 6 have fixed results only. Unchanged networks in that batch reuse their fixed test scores.

A change of a single win is 2.08 percentage points on the fixed benchmark and 4.17 on fresh deals. Outcomes from different seats on the same sequence are correlated. Use several generations of fresh results and a separate paired tournament before making any release decision.

New results keep the number of wins on each three-seat rotation in `winsBySeed`, one digit per deal sequence, when there are no draws. An approximate 95% interval uses a Student t critical value and the sample standard error of those sequence win rates. It describes a single test. Rechecking the same deals, looking across many generations or comparing different opponents requires separate evidence.

Rows from `screen: 2` onward use a safeguard for doubles during selection. At scores of −26 or lower, even six points cannot lift the team above the network’s −20 input floor. The bot uses the original score evaluation there so it still sees the cost of a failed bid. Earlier heats replay with their original rules. This one-way migration keeps the V2 tests unchanged.

Rows marked `screen: 3` prioritize the solo matchup measured on the chart. Each candidate plays all 18 solo games against two copies of V2, with 16 samples for all three seats and a 16% neural blend for the challenger. The fast screen omits the full policy’s two-auction forecast and exhaustive endgame. The 24 doubles games keep their original opponent rotation and eight samples. The second mirrored mutation pair now uses a wider noise scale of 0.25 alongside the first pair at 0.10.

The parent stays unless a mutation wins more solo games and wins at least as many doubles games as the parent minus two. Among eligible mutations, solo wins rank first and doubles wins break ties. Exact ties go to the earlier variant. The archived average fitness is still available for historical comparisons. Training outcomes determine selection before any full-budget tests start. The chart’s fixed and fresh panels are unchanged.

## Operating the experiment

GitHub checks every five minutes at minutes 2, 7, 12 and so on. Delayed and skipped jobs are possible. A manual run or an edit to the workflow also requests one generation. The Mac takes over on demand and runs continuously while awake. The Mac uses eight workers and GitHub uses four. Both use the same pinned code, an expiring 35-minute lease on the results branch and fast-forward Git pushes. GitHub skips if the Mac owns a generation. Starting the Mac during a cloud run waits until that run finishes. An interruption can discard an unfinished generation. The last committed network remains available. Never publish from an outdated clone.

A run reports confirmed game counts in `runner.json` after 105, 210, 240 and 264 games. The training and V2 test pools return games in schedule order, so the count can lag a few games. The next result arrives after 210 training matches and 72 V2 tests. Each new generation starts at zero with its own start time. A skipped or delayed status update can make the bar jump. Status updates during play never publish a partial checkpoint or heat.

Each completed relay generation commits a checkpoint, a summary with training and testing seconds and a compressed game record under heats. The historical seven generations predate the relay. They are excluded from speed comparisons. Completed-hand scores are logged only after the deal. They are not exposed to players. A failed validation stops publication. Review the Actions log if no update appears for more than a day. A failed job can update the runner status while leaving the previous result intact. Compare the latest generation and commit before rerunning a failed job. Never force push the data. An older model can be recovered from the Git history of checkpoint.json. Disabling the workflow stops additional jobs. Existing files remain available. GitHub can suspend a public repository's schedule after 60 days without activity.

The job uses a standard GitHub Linux runner, with a 30-minute timeout, no billable AI services, no custom cache and no uploaded artifacts. Standard public runner pricing and account settings may change. Keep the simulator, environment and schedule fixed between comparable tests. The history includes a policy checksum. If the rules, code or frozen models change, start a separate series.

To run a single experiment locally on a copy, use Python 3.13 from this branch. The command uses CPU and updates the files in the provided directory.

```sh
git clone --single-branch --branch shmir-history https://github.com/Dmarky9873/smear.git ../shmir-results
PYTHONHASHSEED=0 python -m backend.shmir_track --data ../shmir-results --workers 2
```

To try an independent line of descent without any existing weights, use a fresh output directory. The final comparison plays on seeds separate from those used for selection.

```sh
python -m backend.shmir_evolve --random-start --out ../shmir-scratch --workers 2
```

To try the founder in a development game, set SMEAR_EXPERIMENTAL_SHMIR=1 on the API and VITE_EXPERIMENTAL_SHMIR=1 on the Play UI. The scheduler never changes the checkout's model files.
