import argparse
import sys
import pandas as pd
from pathlib import Path
from lint_ii import ReadabilityAnalysis

def calculate_readability(text: str) -> dict:
    """Calculate readability metrics for a given text."""
    try:
        analysis = ReadabilityAnalysis.from_text(text)
        return {
            "lint_score": analysis.lint.score,
            "min_lint_score": analysis.min_lint_score,
            "max_lint_score": analysis.max_lint_score,
        }
    except Exception:
        return {
            "lint_score": None,
            "min_lint_score": None,
            "max_lint_score": None,
        }

def main(input_path: Path, output_file=None):
    """Run evaluation on a parquet file and optionally write to output file."""

    def _run(out):
        def log(msg=""):
            print(msg, file=out)
            if output_file:
                print(msg)  # Also print to console

        log(f"Loading results from {input_path}...")

        results_df = pd.read_parquet(input_path)

        log(f"\nTotal rows: {len(results_df)}")
        log(f"Columns: {results_df.columns.tolist()}")

        # Calculate readability scores for original and simplified sentences
        log("\n--- Calculating Readability Scores ---\n")

        original_scores_cache = []
        simplified_scores_cache = []

        for idx, row in results_df.iterrows():
            original = row["original"]
            simplified = row["simplified"]

            original_scores = calculate_readability(original)
            simplified_scores = calculate_readability(simplified)
            original_scores_cache.append(original_scores)
            simplified_scores_cache.append(simplified_scores)

            log(f"--- Sentence {idx + 1} ---")
            log(f"Original:   {original}")
            log(f"Simplified: {simplified}")
            log(f"Original LINT Score:   {original_scores['lint_score']}")
            log(f"Simplified LINT Score: {simplified_scores['lint_score']}")
            
            # Calculate improvement only if both scores are available
            if original_scores['lint_score'] is not None and simplified_scores['lint_score'] is not None:
                improvement = original_scores['lint_score'] - simplified_scores['lint_score']
                # Only consider it an improvement if simplified score is lower (better)
                if improvement > 0:
                    log(f"Improvement: {improvement:.2f}")
                    log(f"Final Text: {simplified}")
                    log(f"Final LINT Score: {simplified_scores['lint_score']}")
                else:
                    log(f"No improvement (keeping original)")
                    log(f"Final Text: {original}")
                    log(f"Final LINT Score: {original_scores['lint_score']}")
            else:
                log("Improvement: N/A (score unavailable)")
                log(f"Final Text: {original}")
                log(f"Final LINT Score: {original_scores['lint_score']}")
            log()

        # Reuse cached scores for summary statistics
        results_df["original_lint"] = [s["lint_score"] for s in original_scores_cache]
        results_df["simplified_lint"] = [s["lint_score"] for s in simplified_scores_cache]
        
        # Calculate improvement only for rows where both scores exist AND there's an actual improvement
        def calculate_improvement(row):
            if row["original_lint"] is not None and row["simplified_lint"] is not None:
                diff = row["original_lint"] - row["simplified_lint"]
                return diff if diff > 0 else 0  # Only positive improvements count
            return None
        
        results_df["improvement"] = results_df.apply(calculate_improvement, axis=1)
        
        # Determine final LINT score (use simplified only if it's better, otherwise use original)
        def get_final_lint(row):
            if row["original_lint"] is not None and row["simplified_lint"] is not None:
                if row["simplified_lint"] < row["original_lint"]:
                    return row["simplified_lint"]
            return row["original_lint"]
        
        results_df["final_lint"] = results_df.apply(get_final_lint, axis=1)

        # Filter out None values for statistics
        valid_original = results_df["original_lint"].dropna()
        valid_simplified = results_df["simplified_lint"].dropna()
        valid_improvement = results_df["improvement"].dropna()
        valid_final = results_df["final_lint"].dropna()
        
        # Count how many sentences were actually improved
        improved_count = (results_df["improvement"].dropna() > 0).sum()

        log("\n--- Summary Statistics ---")
        log(f"Average Original LINT Score:   {valid_original.mean():.2f} ({len(valid_original)}/{len(results_df)} valid)")
        log(f"Average Simplified LINT Score: {valid_simplified.mean():.2f} ({len(valid_simplified)}/{len(results_df)} valid)")
        log(f"Average Final LINT Score:      {valid_final.mean():.2f} ({len(valid_final)}/{len(results_df)} valid)")
        log(f"Sentences improved:            {improved_count}/{len(results_df)}")
        log(f"Average Improvement:           {valid_improvement.mean():.2f} ({len(valid_improvement)}/{len(results_df)} valid)")

    if output_file:
        with open(output_file, "w", encoding="utf-8") as out:
            _run(out)
    else:
        _run(sys.stdout)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate readability of simplified text results")
    parser.add_argument("--input", required=False, default="results.parquet",
                        help="Path to input parquet file (default: results.parquet)")
    parser.add_argument("--output", required=False, default=None,
                        help="Path to output text file (default: print to console only)")
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = Path(__file__).parent / input_path
    
    main(input_path, args.output)