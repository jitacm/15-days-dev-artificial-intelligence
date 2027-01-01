"""CPU lexical retrieval and pairwise supervised scoring; only visible text enters scores."""
import math
import re
import unicodedata
import numpy as np
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TOKEN = re.compile(r"[\w]+(?:[./:#-][\w]+)*",re.UNICODE)
FEATURES = ["word_cosine", "char_cosine", "title_cosine", "bm25_normalized", "token_jaccard", "query_coverage", "code_overlap"]

def normalized(s):
    return " ".join(unicodedata.normalize("NFKC", str(s)).casefold().split())

def tokens(s):
    return TOKEN.findall(normalized(s))

def word_tokens(s):
    # retain dotted and hyphenated identifiers + component terms.
    result=[]
    for token in tokens(s):
        result.append(token)
        parts=re.split(r"[./:#-]",token)
        if len(parts)>1: result.extend(p for p in parts if p)
    return result

def codes(s):
    found=re.findall(r"\b(?:[A-Za-z_][\w]*(?:Error|Exception)|(?:HTTP\s*)?[45]\d{2}|[A-Z][A-Z0-9_]{3,})\b", str(s))
    return {re.sub(r"^HTTP\s*(?=[45]\d{2}$)","",item) for item in found}

def body_text(r):
    return (str(r.title)+" "+str(r.description)).strip()

class BM25:
    def __init__(self,docs):
        self.counts=[Counter(word_tokens(x)) for x in docs]
        self.length=np.asarray([sum(c.values()) for c in self.counts],dtype=float)
        self.avg=max(1.,float(self.length.mean()))
        df=Counter()
        for c in self.counts: df.update(c.keys())
        n=len(docs)
        self.idf={t:math.log1p((n-k+.5)/(k+.5)) for t,k in df.items()}
    def score(self,q):
        query=set(word_tokens(q)); idf=sum(self.idf.get(t,0) for t in query)
        length_norm=1.5*(.25+.75*self.length/self.avg)
        result=np.zeros(len(self.counts))
        for t in query:
            weight=self.idf.get(t,0)
            if not weight: continue
            tf=np.fromiter((c.get(t,0) for c in self.counts),float)
            result+=weight*tf*2.5/(tf+length_norm)
        return np.clip(result/(2.5*idf) if idf else result,0,1)

class RetrievalIndex:
    def __init__(self,frame):
        if frame.empty: raise ValueError("Cannot index an empty corpus")
        self.frame=frame.copy()
        self.docs=[body_text(r) for r in frame.itertuples()]
        titles=[str(t) or " " for t in frame.title]
        self.word=TfidfVectorizer(tokenizer=word_tokens,token_pattern=None,lowercase=False,ngram_range=(1,2),sublinear_tf=True)
        self.char=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),sublinear_tf=True)
        self.title=TfidfVectorizer(tokenizer=word_tokens,token_pattern=None,lowercase=False,ngram_range=(1,2),sublinear_tf=True)
        self.word_matrix=self.word.fit_transform(self.docs)
        # For unusually short text, char_wb can have no 3-grams; use shorter ngrams.
        try: self.char_matrix=self.char.fit_transform(self.docs)
        except ValueError:
            self.char.set_params(ngram_range=(1,3)); self.char_matrix=self.char.fit_transform(self.docs)
        try: self.title_matrix=self.title.fit_transform(titles)
        except ValueError: self.title_matrix=self.title.fit_transform(self.docs)
        self.bm=BM25(self.docs)
        self.token_sets=[set(word_tokens(d)) for d in self.docs]
        self.code_sets=[codes(d) for d in self.docs]

    def feature_matrix(self,title,description):
        text=(title+" "+description).strip()
        qt=set(word_tokens(text)); qc=codes(text)
        word=cosine_similarity(self.word.transform([text]),self.word_matrix)[0]
        char=cosine_similarity(self.char.transform([text]),self.char_matrix)[0]
        title_score=cosine_similarity(self.title.transform([title or text]),self.title_matrix)[0]
        bm=self.bm.score(text)
        overlap=np.asarray([len(qt & ds) for ds in self.token_sets],float)
        union=np.asarray([len(qt | ds) for ds in self.token_sets],float)
        code_overlap=np.asarray([len(qc & cs)/len(qc | cs) if qc and cs else 0. for cs in self.code_sets])
        return np.column_stack([word,char,title_score,bm,overlap/np.maximum(1,union),overlap/max(1,len(qt)),code_overlap])

    def explanation(self,title,description,index):
        q=set(word_tokens(title+" "+description)); d=self.token_sets[index]
        shared=sorted(q & d,key=lambda t:(-self.bm.idf.get(t,0),t))
        return {"shared_terms":shared[:12],"shared_error_indicators":sorted(codes(title+" "+description)&self.code_sets[index])}

CATEGORY_FEATURES=["category_distribution_similarity","category_top_match"]
def category_features(a,b):
    # Similarity of text-derived category distributions (not true category labels).
    dot=a@b.T
    return np.stack([dot,(np.argmax(a,axis=1)[:,None]==np.argmax(b,axis=1)[None,:]).astype(float)],axis=-1)

def category_probabilities(model,docs,classes=None):
    p=model.predict_proba(docs)
    if classes is None:return p
    aligned=np.zeros((len(docs),len(classes)))
    for i,c in enumerate(model.classes_):
        aligned[:,classes.index(c)]=p[:,i]
    return aligned

def score_methods(features,model,category_pair=None,category_ranker=None):
    result={
        "word_tfidf":features[:,0],
        "character_tfidf":features[:,1],
        "bm25":features[:,3],
        "hybrid":features@np.array([.30,.25,.15,.20,.05,.04,.01]),
        "supervised":model.predict_proba(features)[:,1],
    }
    if category_pair is not None and category_ranker is not None:
        result["category_aware"]=category_ranker.predict_proba(np.column_stack([features,category_pair]))[:,1]
    return result
