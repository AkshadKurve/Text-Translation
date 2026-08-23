import sacrebleu
import json
import os
import argparse
from pathlib import Path

def evaluate_translation(ground_truth_file: str, predictions_file: str, output_dir: str):
    """
    Evaluate Translation performance using BLEU and chrF.
    Expects JSON files where keys are sample IDs and values are texts.
    """
    with open(ground_truth_file, 'r', encoding='utf-8') as f:
        ground_truths = json.load(f)
    with open(predictions_file, 'r', encoding='utf-8') as f:
        predictions = json.load(f)
        
    refs = []
    hyps = []
    
    for key in ground_truths.keys():
        if key in predictions:
            refs.append(ground_truths[key])
            hyps.append(predictions[key])
            
    if not refs:
        print("No matching keys found between ground truth and predictions.")
        return
        
    bleu = sacrebleu.corpus_bleu(hyps, [refs])
    chrf = sacrebleu.corpus_chrf(hyps, [refs])
    
    results = {
        "BLEU": bleu.score,
        "chrF": chrf.score,
        "num_samples": len(refs)
    }
    
    os.makedirs(output_dir, exist_ok=True)
    out_file = Path(output_dir) / "translation_evaluation_results.json"
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4)
        
    print(f"Translation Evaluation Results saved to {out_file}")
    print(f"BLEU: {bleu.score:.4f}")
    print(f"chrF: {chrf.score:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True, help="Path to ground truth JSON")
    parser.add_argument("--pred", required=True, help="Path to predictions JSON")
    parser.add_argument("--out", default="outputs/evaluation", help="Output directory")
    args = parser.parse_args()
    
    evaluate_translation(args.gt, args.pred, args.out)
