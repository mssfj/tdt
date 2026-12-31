# E188 final report • Vast 69089235 • 2026-12-31 UTC

**STOP on accuracy.** The three TDT runs met the operational convergence rule. No pair beat matched STE. The mean paired validation difference was −8.6467 percentage points, SE 0.2395 pp (three seeds only). The old failure and first candidate failure remain failures. See DIAGNOSIS.md for the independent corrected gate.

|Seed|TDT best / stop in N|TDT val CE|TDT val %|STE epoch|STE val CE|STE val %|Δ pp|TDT / STE seconds|TDT / STE peak allocated bytes|
|---|---|---|---|---|---|---|---|---|---|
|0|30 / 50|0.39609|90.36|55|0.05415|98.56|−8.20|1568.66 / 54.24|29655040 / 92686336|
|1|97 / 117|0.39273|89.64|35|0.06127|98.36|−8.72|3687.36 / 39.66|29655040 / 126240768|
|2|100 / 120|0.39822|89.60|57|0.06009|98.62|−9.02|3710.04 / 55.59|29655040 / 159795200|

CE-selected validation means were 89.8667% TDT and 98.5133% STE. Historical E24-fixed validation was 98.10%, 98.50%, 98.30% (mean 98.30%). That historical study already used official test data. Official results here are secondary and were collected once per selected model after freeze.

|Seed|TDT test %|STE test %|
|---|---|---|
|0|90.87|98.28|
|1|90.47|98.21|
|2|90.59|98.34|
|Mean|90.6433|98.2767|

G1 ran in the fixed alternating order. K8 minus K4 audit CE reductions were −0.1304916 and −0.1634365. K4 completed 4,216 and 4,206 attempts in 180 s. K=4 and N=704 were frozen. G0 through G1 took 831.74 s from corrected smoke and also fit 30 minutes from the original smoke. The historical audit overlap was 4,984 IDs and the pilot audit images had historical training exposure. See v2/pilot/report.json for equal-attempt and timed metrics. The STE and TDT speed measurements use graph and eager execution respectively and include the overheads specified by their own protocols.

After 30N most accepted changes were sign flips. End densities were 85.67%, 86.07%, 86.26%. Across 197 late checks, 54 examples were rescued and 52 harmed. The train-only diagnostic batches excluded current training IDs and may have earlier training exposure. Final validation CE exceeded selected CE on every seed. Operational convergence measures a plateau of best CE and allows deterioration. Three pairs are insufficient to infer broad generalization.

## Evidence and verification

Run sha256sum -c SHA256SUMS from the extracted directory, then sha256sum -c v2/pretest.sha256. v2/results.json SHA256 is 36c1d0265d92d394001ab9507274c10feaabf802ab61bcd55ed8b51d007832cd. v2/official.json has all six post-freeze results. analysis.json and summarize.py verify accepted edits, checkpoint codes, late audit IDs, stopping and selection. v2/tdt*/latest.pt holds restart state. Steps and curves allow reconstruction of validation boundaries. The additive patch was checked against frozen HEAD and fetched origin/dev b06a737. No push. Apply to a clean checkout with git apply --check E188-69089235.patch before git apply E188-69089235.patch. Original sources and proof remain untouched. The instance-specific native library is archived separately for provenance. Rebuild from audited source.

## Accounting

Conservative start 02:08 UTC, test finished 05:13:10 UTC. At 05:13:21 eth0 showed 517,374,276 RX and 193,351,676 TX bytes including setup and unrelated interface traffic, approximately $0.02369 combined at $33.334/TB. The bound through that reading was $5.252 including the entire $4 earlier-cost and network reserve. Subsequent transfer or idle time is additional to the meter reading. Each additional 100 MB transferred costs about $0.00333 within the reserve. The external billing monitor remains authoritative. No rental API or credentials were used. No research jobs remained after test. The instance needs external stop after handoff.
