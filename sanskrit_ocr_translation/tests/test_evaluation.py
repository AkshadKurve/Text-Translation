import pytest
import json
import os
import tempfile
from scripts.evaluate_ocr import evaluate_ocr
from scripts.evaluate_translation import evaluate_translation

def test_evaluate_ocr():
    gt = {"1": "hello world", "2": "test sample"}
    pred = {"1": "helo world", "2": "test sample"}
    
    with tempfile.TemporaryDirectory() as tmpdir:
        gt_path = os.path.join(tmpdir, "gt.json")
        pred_path = os.path.join(tmpdir, "pred.json")
        out_dir = os.path.join(tmpdir, "out")
        
        with open(gt_path, 'w') as f:
            json.dump(gt, f)
        with open(pred_path, 'w') as f:
            json.dump(pred, f)
            
        evaluate_ocr(gt_path, pred_path, out_dir)
        
        out_file = os.path.join(out_dir, "ocr_evaluation_results.json")
        assert os.path.exists(out_file)
        with open(out_file, 'r') as f:
            results = json.load(f)
            assert "WER" in results
            assert "CER" in results

def test_evaluate_translation():
    gt = {"1": "hello world", "2": "test sample"}
    pred = {"1": "hello universe", "2": "test sample"}
    
    with tempfile.TemporaryDirectory() as tmpdir:
        gt_path = os.path.join(tmpdir, "gt.json")
        pred_path = os.path.join(tmpdir, "pred.json")
        out_dir = os.path.join(tmpdir, "out")
        
        with open(gt_path, 'w') as f:
            json.dump(gt, f)
        with open(pred_path, 'w') as f:
            json.dump(pred, f)
            
        evaluate_translation(gt_path, pred_path, out_dir)
        
        out_file = os.path.join(out_dir, "translation_evaluation_results.json")
        assert os.path.exists(out_file)
        with open(out_file, 'r') as f:
            results = json.load(f)
            assert "BLEU" in results
            assert "chrF" in results
