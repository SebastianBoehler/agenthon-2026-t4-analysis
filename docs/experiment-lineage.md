# Proof of Alpha: experiment lineage

This record separates development diagnostics, public-practice selection,
and the sealed Final procedure. Dates are in 2026. A discarded option was
not included in the documented Final procedure; it was not necessarily
shown inferior. Rows are grouped by decision, not an exhaustive run log. No missing run numbers were inferred or filled in.

**Sources.** The [participant provenance record][prov] documents the decision
rules and limitations. The organizer's [5.3.0 source snapshot][scorer],
[practice-unit clarification][practice], and [public execution diagnosis][crash]
are independent references. Earlier
Development observations are not comparable with the verified Final score.
The [reproduction guide][artifact] shows how to inspect and run the public
procedure, not how to reproduce the sealed outcome.

| When | Evidence class | Comparison, decision and limits |
|---|---|---|
| September; before the October repair cycle | Development, synthetic schema check | In an 11-unit mock, omitting an inapplicable null label raised structurally admissible outputs from 5 to 11. This was an output-contract fix, not an accuracy increase. The internal handoff reports this count; raw records are not included. |
| Late September / early October; organizer reply October 4 | Development, execution only | A hosted candidate voluntarily returned exit 1 after successful model responses; no predictive comparison against the earlier baseline was possible. Local transport diagnostics reproduced a parsing failure for one response shape, but the official exception and payload shape were not established. The organizer confirmed the completion/exit sequence, not the local root-cause hypothesis ([public diagnosis][crash]). |
| Early October; before public-practice reselection | Design / evidence-policy correction | Retired historical width factors 1.5 (regression/ranking), 2.0 (basis-point changes) and 2.5 (numeric classification); temporarily restored identity scaling. Old retention decisions were not clean eligible selectors. The underlying per-task branches and documented floor are separate. Group size 6 did not complete as a comparison; do not infer that the retained grouping is optimal ([selection history][prov]). |
| Early October correctness cycle | Design, synthetic controls | Explicit foreign entity IDs were rejected rather than silently remapped; entity-specific histories were used for the volatility floor; fixed-base growth was distinguished from a comparative to be printed in a future report; nonfinite recalculation was guarded. Exact quotation checks were repaired at chunk boundaries and for Unicode-normalized offsets. These changes address reproduced defects, not measured prediction improvements. |
| October 10; public data retrieved October 7 | Public practice, interval selection | Three full runs of source 66388d6 on ten practice units used a hosted Nemotron 3 Super stand-in, not the official House environment. One common multiplier was searched from 0.5 to 3.0 on the nominal 90% interval score. Adoption required a mean log score ratio at most log(0.95), improvement on at least two thirds of units and leave-one-unit-out optima on the same side of one. The seven units with documented initial values selected 2.3 (five improved; mean log ratio −0.243); an all-nine sensitivity check chose 2.4 (seven improved). Adopted 2.3 from the seven-unit check. This is in-sample, practice-only evidence. Event probabilities and pure-label placeholders were unchanged. |
| October 10; rule defined October 7 | Public practice, revision labels | On one 12-row practice unit with first-release vintages, same-stage historical majority got 7/12; six fresh model runs got 4 or 5/12. The last-revision alternative got 6/12 and did not meet the stated adoption rule. Applied to labels only, not points or intervals. No independent family-level transfer evidence. |
| October 10, 23:08 UTC | Public practice, growth-sample filter | One eight-row EPS-growth unit tested ratios 1.5, 1.75 and 2.0 against a practice baseline. The 1.5 threshold was adopted based on the reported 38% mean MAE improvement across two fresh runs; the others did not meet the stated 25% bar. The guard keeps the original pool if all samples would be discarded. This is a unit-specific selection, not evidence that the underlying forecasting error is resolved. |
| October 10–11 | Design, operational diagnostics | Compared 4 and 8 forecast workers with the hosted stand-in; adopted 8 and ended collection at the reasons window once all entities had three samples. A separate slow-wave control motivated a ready-state extra call if predicted to finish by 360 s (scaled with the card). A synthetic retrieval-timeout control motivated halving evidence on retry, up to twice; a three-unit live check saw no timeouts and was unchanged. Timing regimes are not production parity, and these checks did not measure forecast skill. |
| October 11 | Design, reasoning proxy; no outcomes | Three driver-assignment prompt variants failed the predeclared local proxy adoption criteria; the current reasons prompt stayed. Proxy rerun noise and a non-organizer judge prevent a claim about official reason quality. Other investigated options included thinking mode, latest-level anchoring, shrinking points toward the naive estimate and alternate pooling. Their historical rejection is not a controlled finding and did not qualify them for Final selection ([provenance][prov]). |
| Final and verification, October | Final procedure only | The [public artifact][artifact] pins the submitted container and release-source lineage. The organizer's Final evaluation used sealed units. These records establish which implementation was submitted, not component effects, confidence intervals, or transfer. |
| December 6; after the competition | Public practice, technical report | Three fresh full runs of source 42cce92 (agent code identical to the submitted 629bc4c) on the ten practice units, with the same hosted Nemotron 3 Super stand-in. Used only for the report's analysis: per-question scores against the naive rule, an offline ablation (one answer vs. pooled vs. widened, re-parsed from the logged replies), coverage before and after widening, a leave-one-unit-out check of the widening factor, and a rated random sample of 30 quotes. No code or constant changed. In-sample, since the same outcomes selected the widening factor and label rules in October ([report evaluation][eval]). |

## What is and is not released

Only aggregate public-practice comparisons, synthetic control summaries,
and public organizer statements are included in this record. It contains no
private or Final unit rows, hidden scores, protected documents, or vendor
data. During the competition, practice outcomes were kept private by the
frozen evaluation plan of 7 October. After the competition, the practice
outcomes we collected from public sources, the three December runs with
every model call, and the analysis scripts are released for the technical
report ([report evaluation][eval]). The local Development
notes were used to order events and preserve failures; where they are the
sole record of a count, that is identified explicitly. The exact candidate
exception, real service latency profile, independent interval coverage, and
budget-matched component effects remain unresolved.

[artifact]: ../README.md
[prov]: ../baselines/vector_agent/ARTIFACT_PROVENANCE.md
[scorer]: https://github.com/Agenthon-2026/track4-analysis-public/tree/11852111d268766fef7772ce5edfaccc1718c763
[practice]: https://github.com/Agenthon-2026/track4-analysis-public/issues/24#issuecomment-6090644107
[crash]: https://github.com/Agenthon-2026/track4-analysis-public/issues/22#issuecomment-5985154706
[eval]: ../paper/eval/README.md
