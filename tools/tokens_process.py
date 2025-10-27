#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Token Statistics Tool for Model Output Analysis

This script analyzes token consumption of model outputs from evaluation results.
It reads configuration files to get tokenizer paths and processes all result JSON files.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import csv

# Add opencompass to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from transformers import AutoTokenizer
except ImportError:
    print("Error: transformers library not found. Please install it: pip install transformers")
    sys.exit(1)


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Calculate token statistics from model evaluation results"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Model path (e.g., /data1/Qwen2.5-7B-Base, /data1/WiroAI-Finance-Qwen-7B)"
    )
    parser.add_argument(
        "--dataset_type",
        type=str,
        required=True,
        help="Dataset type (e.g., financeiq)"
    )
    parser.add_argument(
        "--timestamp",
        type=str,
        default=None,
        help="Specific timestamp folder (e.g., 20251024_132925). If not provided, uses the latest one"
    )
    return parser.parse_args()


def extract_model_name_from_path(model_path: str) -> str:
    """
    Extract model name from model path
    
    Args:
        model_path: Full path to the model (e.g., /data1/Qwen2.5-7B-Base)
        
    Returns:
        Model name (e.g., Qwen2.5-7B-Base)
    """
    # Get the last component of the path
    return Path(model_path).name




def get_timestamp_dir(base_path: Path, timestamp: str = None) -> Path:
    """
    Get the timestamp directory (either specified or latest)
    
    Args:
        base_path: Base directory containing timestamp folders
        timestamp: Optional specific timestamp folder name. If None, finds the latest one
        
    Returns:
        Path to the timestamp directory
    """
    if not base_path.exists():
        raise FileNotFoundError(f"Directory not found: {base_path}")
    
    # If timestamp is specified, use it directly
    if timestamp:
        specified_dir = base_path / timestamp
        if not specified_dir.exists() or not specified_dir.is_dir():
            raise FileNotFoundError(
                f"Specified timestamp directory not found: {specified_dir}\n"
                f"Please check if the timestamp '{timestamp}' exists in {base_path}"
            )
        return specified_dir
    
    # Otherwise, find the latest timestamp directory
    # List all subdirectories
    timestamp_dirs = [d for d in base_path.iterdir() if d.is_dir()]
    
    if not timestamp_dirs:
        raise FileNotFoundError(f"No timestamp directories found in: {base_path}")
    
    # Sort by name (timestamp format YYYYMMDD_HHMMSS allows lexicographic sorting)
    timestamp_dirs.sort(reverse=True)
    
    return timestamp_dirs[0]


def count_tokens(text: str, tokenizer) -> int:
    """
    Count tokens in text using the provided tokenizer
    
    Args:
        text: Input text
        tokenizer: Loaded tokenizer
        
    Returns:
        Number of tokens
    """
    try:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        return len(tokens)
    except Exception as e:
        print(f"Warning: Error tokenizing text: {e}")
        return 0


def process_json_file(json_path: Path, tokenizer) -> Tuple[str, int, int]:
    """
    Process a single JSON result file
    
    Args:
        json_path: Path to JSON file
        tokenizer: Loaded tokenizer
        
    Returns:
        Tuple of (dataset_name, num_questions, total_tokens)
    """
    dataset_name = json_path.stem  # Filename without extension
    
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if 'details' not in data:
            print(f"Warning: 'details' field not found in {json_path.name}")
            return dataset_name, 0, 0
        
        details = data['details']
        num_questions = 0
        total_tokens = 0
        
        # Iterate through all questions (keys like "0", "1", "2", ...)
        for key, value in details.items():
            if key == 'type':  # Skip the 'type' field
                continue
                
            if isinstance(value, dict) and 'origin_prediction' in value:
                origin_prediction = value['origin_prediction']
                tokens = count_tokens(origin_prediction, tokenizer)
                total_tokens += tokens
                num_questions += 1
        
        return dataset_name, num_questions, total_tokens
        
    except json.JSONDecodeError as e:
        print(f"Warning: Failed to parse JSON file {json_path.name}: {e}")
        return dataset_name, 0, 0
    except Exception as e:
        print(f"Warning: Error processing {json_path.name}: {e}")
        return dataset_name, 0, 0


def main():
    """Main function"""
    args = parse_arguments()
    
    # Extract model name from model path
    model_name = extract_model_name_from_path(args.model_path)
    tokenizer_path = args.model_path
    
    print(f"=" * 80)
    print(f"Token Statistics Analysis")
    print(f"=" * 80)
    print(f"Model Path: {args.model_path}")
    print(f"Model Name: {model_name}")
    print(f"Dataset Type: {args.dataset_type}")
    if args.timestamp:
        print(f"Timestamp: {args.timestamp} (specified)")
    else:
        print(f"Timestamp: (will use latest)")
    print()
    
    # Step 1: Verify model path exists
    print("Step 1: Verifying model path...")
    model_path_obj = Path(args.model_path)
    if not model_path_obj.exists():
        print(f"Error: Model path does not exist: {args.model_path}")
        sys.exit(1)
    print(f"Model path verified: {args.model_path}")
    
    # Step 2: Load tokenizer
    print("\nStep 2: Loading tokenizer...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            trust_remote_code=True
        )
        print(f"Tokenizer loaded successfully from: {tokenizer_path}")
    except Exception as e:
        print(f"Error: Failed to load tokenizer: {e}")
        sys.exit(1)
    
    # Step 3: Find timestamp directory (specified or latest)
    if args.timestamp:
        print("\nStep 3: Using specified timestamp directory...")
    else:
        print("\nStep 3: Finding latest evaluation results...")
    base_path = Path(__file__).parent / "outputs" / args.dataset_type / model_name
    
    try:
        timestamp_dir = get_timestamp_dir(base_path, args.timestamp)
        print(f"Using timestamp: {timestamp_dir.name}")
        
        results_dir = timestamp_dir / "results" / f"{model_name}-vllm"
        if not results_dir.exists():
            raise FileNotFoundError(f"Results directory not found: {results_dir}")
        
        print(f"Results directory: {results_dir}")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
    
    # Step 4: Process all JSON files
    print("\nStep 4: Processing JSON files...")
    json_files = sorted(results_dir.glob("*.json"))
    
    if not json_files:
        print(f"Error: No JSON files found in {results_dir}")
        sys.exit(1)
    
    print(f"Found {len(json_files)} JSON files")
    print()
    
    # Collect statistics
    statistics = []
    total_questions_all = 0
    total_tokens_all = 0
    
    for json_file in json_files:
        dataset_name, num_questions, total_tokens = process_json_file(json_file, tokenizer)
        
        if num_questions > 0:
            avg_tokens = total_tokens / num_questions
            statistics.append({
                'dataset_name': dataset_name,
                'num_questions': num_questions,
                'total_tokens': total_tokens,
                'avg_tokens': avg_tokens
            })
            total_questions_all += num_questions
            total_tokens_all += total_tokens
    
    # Step 5: Display results
    print("=" * 80)
    print("Token Statistics Results")
    print("=" * 80)
    print(f"{'Dataset Name':<50} {'Questions':<12} {'Total Tokens':<15} {'Avg Tokens':<12}")
    print("-" * 80)
    
    for stat in statistics:
        print(
            f"{stat['dataset_name']:<50} "
            f"{stat['num_questions']:<12} "
            f"{stat['total_tokens']:<15} "
            f"{stat['avg_tokens']:<12.2f}"
        )
    
    print("-" * 80)
    if total_questions_all > 0:
        avg_tokens_all = total_tokens_all / total_questions_all
        print(
            f"{'Overall':<50} "
            f"{total_questions_all:<12} "
            f"{total_tokens_all:<15} "
            f"{avg_tokens_all:<12.2f}"
        )
    print("=" * 80)
    
    # Step 6: Save to CSV
    csv_path = timestamp_dir / "token_statistics.csv"
    print(f"\nStep 5: Saving results to CSV...")
    print(f"CSV file: {csv_path}")
    
    try:
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(
                f,
                fieldnames=['dataset_name', 'num_questions', 'total_tokens', 'avg_tokens']
            )
            writer.writeheader()
            writer.writerows(statistics)
            
            # Add overall row
            if total_questions_all > 0:
                writer.writerow({
                    'dataset_name': 'Overall',
                    'num_questions': total_questions_all,
                    'total_tokens': total_tokens_all,
                    'avg_tokens': total_tokens_all / total_questions_all
                })
        
        print("CSV file saved successfully!")
    except Exception as e:
        print(f"Warning: Failed to save CSV file: {e}")
    
    print("\nToken statistics analysis completed!")


if __name__ == "__main__":
    main()

