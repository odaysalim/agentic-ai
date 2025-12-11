# RAGAS Evaluation for Agentic RAG

This folder contains tools to evaluate the RAG system using [RAGAS](https://docs.ragas.io/).

## Quick Start

```bash
# 1. Install dependencies (in your local Python environment, NOT Docker)
pip install -r evaluation/requirements-eval.txt

# 2. Make sure the RAG API is running
docker compose up -d

# 3. Run quick evaluation (2 metrics, no ground truth needed)
python evaluation/eval_ragas.py --limit 5

# 4. Run full evaluation
python evaluation/eval_ragas.py
```

## Metrics

| Metric | What it measures | Needs ground truth? | Target |
|--------|------------------|---------------------|--------|
| **Faithfulness** | Is the answer grounded in context? | No | > 0.8 |
| **Answer Relevancy** | Does the answer address the question? | No | > 0.8 |
| **Context Precision** | Are relevant chunks ranked higher? | Yes | > 0.7 |
| **Context Recall** | Did we retrieve all needed info? | Yes | > 0.7 |

## Usage Examples

```bash
# Quick test with 3 questions (faithfulness + answer relevancy)
python evaluation/eval_ragas.py --limit 3

# Full evaluation with default metrics
python evaluation/eval_ragas.py

# All 4 metrics (requires ground truth in dataset)
python evaluation/eval_ragas.py --metrics faithfulness answer_relevancy context_precision context_recall

# Custom API URL
python evaluation/eval_ragas.py --api-url http://your-server:8000
```

## Test Dataset

Edit `test_dataset.json` to add your own test questions:

```json
[
  {
    "question": "Your test question?",
    "ground_truth": "Expected answer from documents",
    "expected_route": "hr|infosec|procurement_standards|procurement_ariba|procurement_business"
  }
]
```

## Output

Results are saved to `evaluation/results/ragas_results.json`:

```json
{
  "timestamp": "2025-12-07T17:00:00",
  "results": {
    "faithfulness": 0.85,
    "answer_relevancy": 0.82
  }
}
```

## Improving Ground Truth

For better Context Precision/Recall scores, refine ground truth answers by:
1. Extracting exact text from your documents
2. Including specific article/section references
3. Covering all relevant points the answer should include
