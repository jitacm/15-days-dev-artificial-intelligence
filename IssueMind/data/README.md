# IssueMind · Data guide

Original synthetic reports for this exercise, generated with deterministic product and symptom combinations. No personal or GitHub account data was collected. No separate third-party data licence applies. Run `python generate_data.py` to overwrite both supplied tables.

**raw/issues.csv** has 500 rows and eight fields. Each product has ten failure scenarios. Four accounts of each defect share a group, while a fifth describes a different problem. The same report structures recur across products.

|Field|Meaning|
|---|---|
|issue_id|Integer primary key starting at 1|
|repository|Fictional demo namespace and product slug|
|title|Short text summary|
|description|Narrative, reproduction steps or question|
|category|One of ten symptom families|
|status|Open or closed, for display|
|created_at|Synthetic ISO date|
|duplicate_group|String class shared by duplicates, blank for 100 singletons|

**raw/duplicate_pairs.csv** contains 600 directed examples. Integer issue_a is a held-out query, integer issue_b identifies a candidate and is_duplicate is a binary target. Example `4,1,1` pairs two invoice reports, while `4,5,0` is a different symptom. No group, date, ID or target enters the features. The balanced pair sample does not represent real duplicate prevalence. Normalize case, extract word tokens and use the joined title and body. Evaluation fits IDF on 400 candidates. Interactive search indexes all 500 records.


## Advanced training and imported corpora

The preceding data description and counts apply to the original unchanged synthetic CSVs. The advanced evaluator splits by repository rather than relying only on the original directed split. Every other issue in a split is a candidate, with the current query removed before vectorizer fitting. It treats a nonempty duplicate_group match within the same repository as positive, and all other pairs as negative. This assumption requires complete, reviewed labels for real training data.

For custom training, copy the original schema to a separate directory. All IDs are converted to strings, must be globally unique and cannot overlap between issue_a and issue_b. Pair labels must agree with complete group annotations and both IDs must be in the same repository. Group identifiers must be repository-specific. Categories are required for each training record. Supply at least five distinct repositories with sufficient query records, both positive and negative pairs per split, and class diversity in training cross-fits. Split repositories are selected deterministically with seed 42. Datasets that cannot satisfy these requirements produce an explicit error rather than fabricated data. Provide independent provenance and a held-out real dataset before relying on results.

For search only, JSON arrays or CSV issue records need issue_id, repository and title (description can be optional). Other original fields are optional and missing status becomes unknown. Do not infer duplicate_group or category from an import. The CLI local import converter accepts GitHub-style issue records with number, title, body, state, and optional repository_url/issue url and creation date. A repository can be specified explicitly. No private issue data or live API access is required for the demonstration.
