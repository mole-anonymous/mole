#!/usr/bin/env python3
"""
Script to combine experiment configurations with weeklong timing configurations.
Creates combined YAML files in FinalTraining/combined_scripts directory.
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any


def deep_merge_dicts(dict1: Dict[Any, Any], dict2: Dict[Any, Any]) -> Dict[Any, Any]:
    """
    Deep merge two dictionaries, with dict2 values taking precedence over dict1.
    """
    result = dict1.copy()
    
    for key, value in dict2.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge_dicts(result[key], value)
        else:
            result[key] = value
    
    return result


def load_yaml_file(file_path: Path) -> Dict[Any, Any]:
    """Load and parse a YAML file."""
    with open(file_path, 'r') as f:
        return yaml.safe_load(f) or {}


def save_yaml_file(data: Dict[Any, Any], file_path: Path) -> None:
    """Save data to a YAML file with proper formatting."""
    with open(file_path, 'w') as f:
        f.write("# @package _global_\n")
        yaml.dump(data, f, default_flow_style=False, sort_keys=False, indent=2)


def get_experiment_name(file_path: Path) -> str:
    """Extract experiment name from file path (without .yaml extension)."""
    return file_path.stem


def get_time_duration(file_path: Path) -> str:
    """Extract time duration from weeklong file path (e.g., '1week', '2week')."""
    return file_path.stem


def main():
    # Define paths
    base_dir = Path(__file__).parent / "experiment" / "FinalTraining"
    weeklong_dir = base_dir / "weeklong"
    output_dir = base_dir / "combined_scripts"
    
    # Create output directory if it doesn't exist
    output_dir.mkdir(exist_ok=True)
    
    # Get all experiment files (excluding weeklong directory)
    experiment_files = []
    for file_path in base_dir.glob("*.yaml"):
        if file_path.is_file():
            experiment_files.append(file_path)
    
    # Get all weeklong files
    weeklong_files = list(weeklong_dir.glob("*.yaml"))
    
    print(f"Found {len(experiment_files)} experiment files")
    print(f"Found {len(weeklong_files)} weeklong files")
    
    # Generate all combinations
    combinations_created = 0
    
    for exp_file in experiment_files:
        exp_name = get_experiment_name(exp_file)
        exp_data = load_yaml_file(exp_file)
        
        for week_file in weeklong_files:
            time_duration = get_time_duration(week_file)
            week_data = load_yaml_file(week_file)
            
            # Combine the configurations (experiment first, then weeklong)
            combined_data = deep_merge_dicts(exp_data, week_data)
            
            # Create output filename
            output_filename = f"experiment_{exp_name}_{time_duration}.yaml"
            output_path = output_dir / output_filename
            
            # Save combined configuration
            save_yaml_file(combined_data, output_path)
            
            combinations_created += 1
            print(f"Created: {output_filename}")
    
    print(f"\nSuccessfully created {combinations_created} combined configuration files in {output_dir}")


if __name__ == "__main__":
    main()
