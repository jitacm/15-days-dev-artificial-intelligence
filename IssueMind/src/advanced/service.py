"""Validate JSON, retrieve ranked review candidates and produce triage metadata."""
from pathlib import Path
from functools import lru_cache
import re
import math
import numpy as np
from .retrieval import RetrievalIndex, score_methods, FEATURES, CATEGORY_FEATURES, category_features, category_probabilities, word_tokens, codes
from .training import SCHEMA

METHODS={"word_tfidf","character_tfidf","bm25","hybrid","supervised","category_aware"}

def text_field(v,name,max_chars=20000):
    if not isinstance(v,str) or len(v)>max_chars: raise ValueError(f"{name} must be a string of at most {max_chars} characters")
    return v.strip()

def integer(v,name,lo,hi):
    if isinstance(v,bool) or not isinstance(v,int) or not lo<=v<=hi:
        raise ValueError(f"{name} must be an integer between {lo} and {hi}")
    return v

def cutoff(v):
    if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<v<=1:
        raise ValueError("threshold must be a finite number greater than 0 and at most 1")
    return float(v)

def triage(bundle,title,description,has_evidence):
    model=bundle["category"]; p=model.predict_proba([title+" "+description])[0]
    order=np.argsort(-p,kind="stable")[:3]
    ranked=[{"category":str(model.classes_[i]),"model_score":float(p[i])} for i in order]
    # Scores are not calibrated. Abstain if no corpus evidence or weak model preference.
    status="suggestion" if has_evidence and p[order[0]]>=.45 else "review_required"
    return {"status":status,"suggested_category":ranked[0]["category"] if status=="suggestion" else None,
            "ranked_categories":ranked,"note":"Synthetic-domain category classifier unless retrained on verified labels; model scores are not calibrated."}

def extract_indicators(title,description):
    text=title+"\n"+description
    return {"error_indicators":sorted(codes(text))[:30],
            "versions":sorted(set(re.findall(r"\bv?\d+\.\d+\.\d+(?:[-+][\w.-]+)?\b",text)))[:20],
            "mentions_reproduction":bool(re.search(r"\b(reproduc|steps? to|when I|after )",text,re.I)),
            "mentions_expected_result":bool(re.search(r"\b(expected|should)\b",text,re.I)),
            "mentions_actual_result":bool(re.search(r"\b(actual|instead|observed)\b",text,re.I)),
            "note":"Text pattern extraction only; no diagnosis or verification."}

def impact_review(impact):
    if impact is None: return {"status":"requires_input","message":"Supply verified impact flags to produce a rule-based triage suggestion."}
    if not isinstance(impact,dict): raise ValueError("impact must be an object")
    known={"security_issue","data_loss","service_unavailable","blocks_workflow","workaround_available"}
    if set(impact)-known or any(not isinstance(v,bool) for v in impact.values()):
        raise ValueError("impact accepts only boolean security_issue, data_loss, service_unavailable, blocks_workflow, workaround_available")
    if not impact: return {"status":"requires_input","message":"Provide verified impact flags."}
    if any(impact.get(k) for k in ("security_issue","data_loss","service_unavailable")):
        priority="urgent_review"
    elif impact.get("blocks_workflow"):
        priority="high_review" if not impact.get("workaround_available") else "normal_review"
    elif known<=set(impact): priority="normal_review"
    else: priority="needs_information"
    return {"status":"rule_based_suggestion","priority":priority,"provided_flags":impact,"note":"Based only on reporter-supplied flags; maintainer approval required."}

def structured_draft(title,description,source):
    # Existing text copied, missing fields explicitly marked; never fabricates steps.
    def field(key): return text_field(source.get(key,""),key) or None
    return {"title":title or None,"description":description or None,"steps_to_reproduce":field("steps_to_reproduce"),
            "expected_behavior":field("expected_behavior"),"actual_behavior":field("actual_behavior"),
            "environment":field("environment"),"missing_fields":[k for k in ("steps_to_reproduce","expected_behavior","actual_behavior","environment") if not source.get(k,"").strip()],
            "note":"Review the draft and fill missing details. No inferred reproduction or root cause."}

@lru_cache(maxsize=2)
def local_encoder(model_path):
    # No automatic download; trusted existing local checkpoints only.
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_path,device="cpu",local_files_only=True,trust_remote_code=False)

def semantic_candidates(title,description,idx,eligible,local_path,k):
    if not local_path: return {"status":"not_requested"}
    try:
        path=Path(local_path).resolve()
        if not path.is_dir(): raise ValueError("Semantic checkpoint must be a local model directory")
        model=local_encoder(str(path))
        inds=np.flatnonzero(eligible)
        if not len(inds): return {"status":"unavailable","message":"No eligible candidates"}
        vectors=model.encode([title+" "+description]+[idx.docs[i] for i in inds],normalize_embeddings=True,show_progress_bar=False)
        scores=np.asarray(vectors[1:])@np.asarray(vectors[0])
        order=np.argsort(-scores,kind="stable")[:k]
        return {"status":"experimental","candidates":[{"issue_id":str(idx.frame.index[inds[j]]),"title":str(idx.frame.iloc[inds[j]].title),"cosine_similarity":float(np.clip(scores[j],-1,1))} for j in order],
                "note":"Independent optional semantic ranking; no validated threshold or effect on duplicate decisions."}
    except (ImportError,OSError,ValueError,RuntimeError,TypeError) as exc:
        return {"status":"unavailable","message":str(exc)}

class Analyzer:
    def __init__(self,bundle,corpus,semantic_model=None):
        self.bundle=bundle; self.corpus=corpus; self.semantic_model=semantic_model
        self.index=RetrievalIndex(corpus)
        self.category_matrix=category_probabilities(bundle["category"],self.index.docs)

    def analyze(self,req):
        if not isinstance(req,dict): raise ValueError("Each issue request must be a JSON object")
        raw_id=req.get("issue_id")
        if raw_id is not None and (isinstance(raw_id,bool) or not isinstance(raw_id,(int,str))):
            raise ValueError("issue_id must be a string or integer")
        issue_id=str(raw_id) if raw_id is not None else None
        existing=self.corpus.loc[issue_id] if issue_id in self.corpus.index else None
        title=text_field(req.get("title",str(existing.title) if existing is not None else ""),"title",1000)
        description=text_field(req.get("description",str(existing.description) if existing is not None else ""),"description")
        if not word_tokens(title+" "+description): raise ValueError("Provide a title or description containing words")
        repository=text_field(req.get("repository",str(existing.repository) if existing is not None else ""),"repository",300)
        same=req.get("same_repository_only",bool(repository))
        if not isinstance(same,bool): raise ValueError("same_repository_only must be boolean")
        if same and not repository: raise ValueError("repository required for same_repository_only")
        k=integer(req.get("top_k",5),"top_k",1,50)
        method=req.get("method",self.bundle["method"])
        if not isinstance(method,str) or method not in METHODS: raise ValueError("Unknown method; use "+", ".join(sorted(METHODS)))
        threshold=cutoff(req.get("threshold",self.bundle["thresholds"][method]))
        filters=req.get("filters",{})
        if not isinstance(filters,dict) or set(filters)-{"repository","status","category"}:
            raise ValueError("filters may contain repository, status and category")
        if any(not isinstance(v,str) or not v.strip() for v in filters.values()):
            raise ValueError("filters must contain nonempty strings")
        if "status" in filters and filters["status"].casefold() not in {"open","closed","unknown"}:
            raise ValueError("status filter must be open, closed or unknown")
        include_description=req.get("include_description",False)
        if not isinstance(include_description,bool): raise ValueError("include_description must be boolean")
        impact=impact_review(req.get("impact"))
        draft=structured_draft(title,description,req)
        pool=self.corpus.drop(index=issue_id) if existing is not None else self.corpus
        # Exclude existing query before fitting vocabulary, even in interactive retrieval.
        idx=RetrievalIndex(pool) if existing is not None and not pool.empty else self.index
        if pool.empty:
            eligible=np.zeros(len(idx.frame),dtype=bool)
        else:
            eligible=np.ones(len(idx.frame),dtype=bool)
            if same: eligible&=idx.frame.repository.str.casefold().eq(repository.casefold()).to_numpy()
            for key,value in filters.items():
                eligible&=idx.frame[key].str.casefold().eq(value.strip().casefold()).to_numpy()
        selected=[]; evidence_found=False
        if eligible.any():
            features=idx.feature_matrix(title,description)
            q_cat=category_probabilities(self.bundle["category"],[title+" "+description])
            cat_matrix=self.category_matrix if idx is self.index else category_probabilities(self.bundle["category"],idx.docs)
            cat_pair=category_features(q_cat,cat_matrix)[0]
            scores=score_methods(features,self.bundle["ranker"],cat_pair,self.bundle["category_ranker"])[method]
            # Abstain on very weak textual overlap even if classifier intercept is high.
            evidence=(features[:,0]>.01)|(features[:,1]>.10)
            evidence_found=bool((eligible&evidence).any())
            order=np.argsort(-scores,kind="stable")
            for i in order:
                if not eligible[i] or not evidence[i]: continue
                r=idx.frame.iloc[i]
                item={"issue_id":str(r.issue_id),"repository":str(r.repository),"title":str(r.title),
                      "status":str(r.status),"created_at":str(r.created_at),"score":float(scores[i]),
                      "review_flag":"possible_duplicate" if scores[i]>=threshold else "related_review",
                      "explanation":idx.explanation(title,description,i),
                      "feature_scores":{name:float(v) for name,v in zip(FEATURES+CATEGORY_FEATURES,np.r_[features[i],cat_pair[i]])}}
                if include_description:item["description"]=str(r.description)
                selected.append(item)
                if len(selected)>=k: break
        matches=sum(c["review_flag"]=="possible_duplicate" for c in selected)
        status="possible_duplicates" if matches else ("no_candidates" if not eligible.any() else "no_match_above_threshold")
        return {"status":status,"issue_id":issue_id,"query":{"title":title,"repository":repository or None},
                "retrieval":{"method":method,"threshold":threshold,"threshold_origin":"user_override" if "threshold" in req else "validation_fold",
                             "candidate_count":int(eligible.sum()),"returned":len(selected),"possible_duplicate_count":matches,
                             "same_repository_only":same,"filters":filters,"candidates":selected,
                             "note":"Scores are method-specific, not probabilities; above-threshold results are manual review suggestions, never automatic merges."},
                "triage":triage(self.bundle,title,description,evidence_found),"impact_review":impact,
                "extracted_indicators":extract_indicators(title,description),"issue_draft":draft,
                "semantic_search":semantic_candidates(title,description,idx,eligible,self.semantic_model,k),
                "model_scope":self.bundle["data_scope"]}

    def run(self,request):
        if not isinstance(request,dict):raise ValueError("Request must be a JSON object")
        def one(r):
            try:return self.analyze(r)
            except (ValueError,TypeError,KeyError,AttributeError) as exc:return {"status":"invalid_input","message":str(exc)}
        if "issues" in request:
            issues=request["issues"]
            if not isinstance(issues,list) or not 1<=len(issues)<=100:raise ValueError("issues must be an array of 1–100 requests")
            results=[one(r) for r in issues]
            invalid=sum(r["status"]=="invalid_input" for r in results)
            return {"schema_version":SCHEMA,"status":"partial_error" if invalid else "ok","total":len(results),"invalid":invalid,"results":results}
        return {"schema_version":SCHEMA,**one(request)}
