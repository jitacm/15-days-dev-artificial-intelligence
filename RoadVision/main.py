"""Print measured official-test metrics. No retraining or data access needed."""
import json
from src.data_loader import REPORTS

def main():
    path=REPORTS/"run_summary.json"
    if not path.exists():
        raise SystemExit("Run python prepare_data.py and python train.py first.")
    summary=json.loads(path.read_text())
    print("Selected by validation macro F1:",summary["best_model"])
    print("Official test size:",summary["split_counts"]["Official test"])
    for name,d in summary["models"].items():
        m=d["test"]
        print(f"{name:22} accuracy={m['accuracy']:.4f} macro F1={m['macro_f1']:.4f} ROC AUC={m['roc_auc_macro_ovr']:.4f} log loss={m['log_loss']:.4f}")
if __name__=="__main__":
    main()
