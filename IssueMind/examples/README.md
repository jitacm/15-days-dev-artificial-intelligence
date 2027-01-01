# JSON examples

- request.json: existing synthetic issue 4, explicitly same-repository search and example impact flags.
- batch_request.json: multiple issue requests including a no-candidates example.
- prediction.example.json / batch_prediction.example.json: actual offline model output.
- model_metrics.example.json: actual model training report (synthetic repository-disjoint experiment).
- github_export.example.json / imported_corpus.example.json: fictional export and actual importer result, not a real labeled dataset.

Single request fields:

| Field | Type / meaning |
|---|---|
| title | string, up to 1,000 characters |
| description | string, up to 20,000 characters |
| issue_id | existing integer/string ID to retrieve defaults and exclude self; otherwise optional |
| repository | optional repository context |
| same_repository_only | boolean, defaults true when repository provided |
| filters | object: repository, status, category (case-insensitive exact stored metadata) |
| top_k | integer 1–50, default 5 |
| method | word_tfidf, character_tfidf, bm25, hybrid, supervised, category_aware |
| threshold | finite number >0 and <=1; default method's validated cutoff |
| include_description | boolean, default false; candidate bodies are not returned unless explicitly requested |
| impact | optional verified boolean flags: security_issue, data_loss, service_unavailable, blocks_workflow, workaround_available |
| steps_to_reproduce, expected_behavior, actual_behavior, environment | optional user-provided strings, copied into draft |

At least one word in the visible title or description is required (or provide an existing issue_id). Do not add secret tokens or private material to examples. Issue draft retains supplied text.

Batch input is an object containing an issues array with 1–100 such requests. An invalid item does not prevent other items from being analyzed. CLI return code 2 indicates invalid input, partial errors or missing/incompatible artifacts; stdout is JSON for runtime validation and data errors. Command-line argument parser usage errors may print normal usage text to stderr.

Output status possible_duplicates means at least one returned candidate surpassed threshold and evidence guard; related_review is below threshold. Status no_candidates means filters found no candidates; no_match_above_threshold means none passed threshold among available candidates. Neither status is a guarantee of a unique defect. No automated closure or actual GitHub modification is performed. Optional semantic output is independent of this decision.
