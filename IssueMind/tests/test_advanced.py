"""Executed with unittest (also discovered by pytest)."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.advanced.data import (DEFAULT_DATA, ROOT, frame_from_records, load_training, load_corpus, import_github, read_json, write_json, fingerprint)
from src.advanced.retrieval import RetrievalIndex, word_tokens, score_methods, FEATURES
from src.advanced.training import train, save_bundle, load_bundle, split_repositories, ARTIFACT
from src.advanced.service import Analyzer, impact_review

class AdvancedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame,cls.pairs=load_training()
        cls.bundle,cls.report=train()
        cls.analyzer=Analyzer(cls.bundle,cls.frame)

    def test_original_data(self):
        self.assertEqual(len(self.frame),500)
        self.assertEqual(len(self.pairs),600)
        self.assertEqual(self.report["data_hashes"],fingerprint())
        self.assertEqual(self.frame.repository.nunique(),10)

    def test_group_disjoint(self):
        split=self.report["split_repositories"]
        sets=list(map(set,split.values()))
        self.assertTrue(all(not a&b for i,a in enumerate(sets) for b in sets[i+1:]))
        self.assertEqual(len(set.union(*sets)),10)
        self.assertIn(self.bundle["method"],self.report["test"])

    def test_rank_and_metric(self):
        m=self.report["test"][self.bundle["method"]]
        self.assertGreaterEqual(m["ranking"]["recall_at_5"],0.3)
        self.assertTrue(0<=m["all_candidate_pairs"]["f1"]<=1)
        self.assertEqual(sum(sum(row) for row in m["all_candidate_pairs"]["confusion_matrix"]),self.report["fold_sizes"]["test"]["all_candidate_pairs"])
        self.assertIn("category_aware",self.report["validation_ranking"])

    def test_self_exclusion_and_filters(self):
        r=self.analyzer.run({"issue_id":"4","top_k":5,"filters":{"status":"open"}})
        self.assertNotEqual(r["status"],"invalid_input")
        self.assertEqual(r["retrieval"]["candidate_count"],int(((self.frame.repository=="demo/invoice-editor")&(self.frame.status=="open")&(self.frame.index!="4")).sum()))
        for c in r["retrieval"]["candidates"]:
            self.assertNotEqual(c["issue_id"],"4")
            self.assertEqual(c["repository"],"demo/invoice-editor")
            self.assertEqual(c["status"],"open")
            self.assertIn("shared_terms",c["explanation"])
            self.assertNotIn("duplicate_group",c)

    def test_no_candidate(self):
        r=self.analyzer.run({"title":"Something happened","repository":"absent/repo"})
        self.assertEqual(r["status"],"no_candidates")
        self.assertEqual(r["retrieval"]["candidate_count"],0)

    def test_invalid_batch(self):
        result=self.analyzer.run({"issues":[{"title":"  "},{"title":"error","top_k":False},{"title":"error","threshold":2},{"title":"error","filters":{"status":"unknown"}},{"title":"error","impact":{"security_issue":"yes"}}]})
        self.assertEqual(result["status"],"partial_error")
        self.assertEqual(result["invalid"],4)
        self.assertEqual(len(result["results"]),5)

    def test_score_features_not_labels(self):
        modified=self.frame.copy()
        modified["duplicate_group"]="irrelevant";modified["category"]="irrelevant"
        a=RetrievalIndex(self.frame.iloc[:10]);b=RetrievalIndex(modified.iloc[:10])
        np.testing.assert_allclose(a.feature_matrix("invoice error","save"),b.feature_matrix("invoice error","save"))
        self.assertIn("http",word_tokens("HTTP.Error"))
        self.assertIn("http.error",word_tokens("HTTP.Error"))

    def test_structured_draft_and_indicators(self):
        r=self.analyzer.run({"title":"HTTP 503","description":"TypeError on v1.2.3. Expected success.","steps_to_reproduce":"Open the page"})
        self.assertIn("503",r["extracted_indicators"]["error_indicators"])
        self.assertIn("TypeError",r["extracted_indicators"]["error_indicators"])
        self.assertIn("v1.2.3",r["extracted_indicators"]["versions"])
        self.assertEqual(r["issue_draft"]["steps_to_reproduce"],"Open the page")
        self.assertIsNone(r["issue_draft"]["actual_behavior"])
        self.assertIn("actual_behavior",r["issue_draft"]["missing_fields"])

    def test_impact(self):
        self.assertEqual(impact_review({"data_loss":True})["priority"],"urgent_review")
        self.assertEqual(impact_review({"blocks_workflow":True,"workaround_available":False})["priority"],"high_review")
        self.assertEqual(impact_review({})["status"],"requires_input")

    def test_import_github(self):
        records=[{"number":2,"title":"Error","body":"Trace","state":"OPEN"},
                 {"number":3,"title":"PR","state":"open","pull_request":{}}]
        imported=import_github(records,"owner/repo")
        self.assertEqual(len(imported),1)
        self.assertEqual(imported[0]["issue_id"],"owner/repo#2")
        self.assertEqual(imported[0]["duplicate_group"],"")
        self.assertEqual(imported[0]["status"],"open")
        with self.assertRaises(ValueError):import_github(records)

    def test_empty_corpus_and_duplicate_ids(self):
        with self.assertRaises(ValueError):frame_from_records([])
        row={"issue_id":"1","repository":"a/b","title":"Bug"}
        with self.assertRaises(ValueError):frame_from_records([row,row])
        single=Analyzer(self.bundle,frame_from_records([row]))
        self.assertEqual(single.run({"issue_id":"1"})["status"],"no_candidates")

    def test_strict_json(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bad.json";p.write_text('{"threshold": NaN}')
            with self.assertRaises(ValueError):read_json(p)
            with self.assertRaises(ValueError):write_json(p,{"x":float("nan")})

    def test_serialization_cli(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"bundle.joblib";out=Path(d)/"response.json"
            save_bundle(self.bundle,path);loaded=load_bundle(path)
            self.assertEqual(loaded["method"],self.bundle["method"])
            cmd=[sys.executable,str(ROOT/"main.py"),"--artifact",str(path),"--input",str(ROOT/"examples/request.json"),"--output",str(out)]
            run=subprocess.run(cmd,capture_output=True,text=True,check=True)
            self.assertEqual(json.loads(run.stdout),read_json(out))
            self.assertNotEqual(read_json(out)["status"],"invalid_input")
            missing=subprocess.run([sys.executable,str(ROOT/"main.py"),"--artifact",str(Path(d)/"missing")],capture_output=True,text=True)
            self.assertEqual(missing.returncode,2)
            self.assertEqual(json.loads(missing.stdout)["status"],"error")

    def test_optional_semantics_missing_local(self):
        analyzer=Analyzer(self.bundle,self.frame.iloc[:10],"/missing/local/checkpoint")
        r=analyzer.run({"title":"Invoice editor"})
        self.assertEqual(r["semantic_search"]["status"],"unavailable")

    def test_method_override(self):
        for method in ("word_tfidf","character_tfidf","bm25","hybrid","supervised","category_aware"):
            r=self.analyzer.run({"title":"invoice editor toolbar save","method":method,"top_k":2,"threshold":.2})
            self.assertEqual(r["retrieval"]["method"],method)
            self.assertEqual(r["retrieval"]["threshold_origin"],"user_override")
            self.assertLessEqual(len(r["retrieval"]["candidates"]),2)

if __name__=="__main__":unittest.main()
