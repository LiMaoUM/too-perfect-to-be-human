# Results

Aggregate results behind the paper's numbers. No human text and no respondent-level record appears in any file.

| File | Paper | Content |
|---|---|---|
| T1_corpus.csv, T2_indomain.csv, T3_logo.json, T4_features.csv | App. A, App. I | corpus counts, in-domain separability, leave-one-generator-out transfer, feature gaps |
| T6_adversarial.csv | App. B | the reward-hacking ladder |
| T7_coevolve.csv, T8_defender_scorecard.json | App. C | early co-evolution rounds and the defender scorecard |
| T9_heldout_judge.json | Sec. 4.2 | held-out detectors and the zero-shot LLM judge per round |
| T10_metric_suite.json | Table 1, App. K | operational metrics per round |
| T11_frontier.json, T11_frontier_31bjudge.json, T12_joint_31bjudge.json | Sec. 4.3, 4.4, Table 2, Table 3 | the frontier of the first trajectory and the joint runs |
| R1a_corner.json, R1b_jointops.json, R1c_partial.json | Sec. 4.3, 4.4 | corner points, joint operating points, length-partial correlation |
| R1d_register.json, R1e_fairness.json | App. I, Sec. 4.4 | surface-feature analysis and the fairness audit |
| R2_frontier_31b.json, R2_frontier_qwen.json, R2b_frontier_new_31b.json | Sec. 4.3 | the six trajectories and the length ablation, gemma-4-31B and Qwen3-8B judges |
| R3_large_31b.json, R3_large_qwen.json | Sec. 4.5, Table 4 | prompted large models |
| R6_judge_validity.json, R6_retrieval.json, R8_curvature.json, R9_public_frontier.json | Sec. 4.2, 4.3 | judge validity, retrieval and curvature detectors, public prompts |
| R7_human_validation.json, rater_h1.json to rater_h3.json | Sec. 4.3, App. G | the human check of the judge: the three coders' corrected scores, 200 items by id; the items themselves include human text and are not released |
| R10_informativeness_summary.csv, R11_lopo_program_language.json, R12_filter_composition.json | Sec. 4.4, App. A | informativeness by program, item and source (count, mean, SD), per-program transfer, filter composition |

`T13_trajectory_from_figure.csv` holds the per-round values plotted in Fig. 3.

The co-evolution artifacts (per-round offender generations and histories) that some scripts point to
under `artifacts/` are not released, so those scripts document the analysis and do not rerun here.
