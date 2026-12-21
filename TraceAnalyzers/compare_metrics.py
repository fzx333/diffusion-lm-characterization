#!/usr/bin/env python3
"""
Compare Multiple Trace Metrics

Loads multiple metrics JSON files and generates a side-by-side comparison.
Useful for comparing different models, configurations, or runs.

Usage:
    python compare_metrics.py <metrics_file1.json> <metrics_file2.json> [...]
    
Output:
    Prints comparison table to console
    Optionally saves to comparison_<timestamp>.json
"""

import json
import sys
from pathlib import Path
from typing import List, Dict, Any


def load_metrics(file_path: str) -> Dict[str, Any]:
    """Load metrics from JSON file."""
    with open(file_path, 'r') as f:
        return json.load(f)


def format_value(value, unit=''):
    """Format a numeric value with appropriate precision."""
    if isinstance(value, float):
        if unit == '%':
            return f"{value:.1f}%"
        elif unit == 'ms':
            return f"{value:.2f} ms"
        elif unit == 'us':
            return f"{value:.2f} μs"
        elif unit == 'tokens/sec':
            return f"{value:.1f} tok/s"
        else:
            return f"{value:.2f}"
    elif isinstance(value, int):
        return f"{value:,}"
    return str(value)


def print_comparison_table(metrics_list: List[Dict[str, Any]]):
    """Print a formatted comparison table."""
    
    # Extract model names
    model_names = []
    for metrics in metrics_list:
        config = metrics.get('configuration', {})
        model_name = metrics.get('metadata', {}).get('trace_file', 'Unknown')
        # Simplify name
        if 'llada' in model_name.lower():
            name = 'LLaDA'
        elif 'llama' in model_name.lower():
            name = 'LLaMA3'
        else:
            name = model_name.split('_')[0]
        
        # Add configuration details
        batch_size = config.get('batch_size', '?')
        input_len = config.get('input_length', '?')
        output_len = config.get('output_length', '?')
        
        model_names.append(f"{name} (bs{batch_size}, in{input_len}, out{output_len})")
    
    # Calculate column widths
    metric_width = 35
    value_width = max(len(name) + 2 for name in model_names)
    
    print("=" * (metric_width + value_width * len(metrics_list) + 2))
    print("PERFORMANCE COMPARISON")
    print("=" * (metric_width + value_width * len(metrics_list) + 2))
    
    # Header
    header = f"\n{'Metric':<{metric_width}}"
    for name in model_names:
        header += f"{name:>{value_width}}"
    print(header)
    print("-" * (metric_width + value_width * len(metrics_list)))
    
    # Overall metrics
    print("\n=== OVERALL PERFORMANCE ===")
    
    rows = [
        ('Model Type', lambda m: m.get('model_type', 'Unknown'), ''),
        ('Total Time', lambda m: m['performance_summary']['total_time_ms'], 'ms'),
        ('GPU Kernel Time', lambda m: m['performance_summary']['gpu_kernel_time_ms'], 'ms'),
        ('CPU Op Time', lambda m: m['performance_summary']['cpu_op_time_ms'], 'ms'),
        ('GPU Utilization', lambda m: m['performance_summary']['gpu_utilization_pct'], '%'),
        ('Throughput', lambda m: m['performance_summary'].get('tokens_per_second', 0), 'tokens/sec'),
        ('Latency per Token', lambda m: m['performance_summary'].get('ms_per_token', 0), 'ms'),
        ('Number of Kernels', lambda m: m['performance_summary']['num_kernels'], ''),
        ('Number of CPU Ops', lambda m: m['performance_summary']['num_cpu_ops'], ''),
    ]
    
    for label, getter, unit in rows:
        row = f"{label:<{metric_width}}"
        for metrics in metrics_list:
            try:
                value = getter(metrics)
                row += f"{format_value(value, unit):>{value_width}}"
            except (KeyError, TypeError):
                row += f"{'N/A':>{value_width}}"
        print(row)
    
    # Kernel breakdown
    print("\n=== KERNEL BREAKDOWN (% of GPU time) ===")
    
    # Get all kernel types across all metrics
    all_kernel_types = set()
    for metrics in metrics_list:
        all_kernel_types.update(metrics['kernel_breakdown'].keys())
    
    for kernel_type in sorted(all_kernel_types):
        row = f"{kernel_type:<{metric_width}}"
        for metrics in metrics_list:
            breakdown = metrics['kernel_breakdown'].get(kernel_type, {})
            pct = breakdown.get('percent_of_gpu_time', 0)
            row += f"{format_value(pct, '%'):>{value_width}}"
        print(row)
    
    # Kernel counts
    print("\n=== KERNEL COUNTS ===")
    
    for kernel_type in sorted(all_kernel_types):
        row = f"{kernel_type:<{metric_width}}"
        for metrics in metrics_list:
            breakdown = metrics['kernel_breakdown'].get(kernel_type, {})
            count = breakdown.get('count', 0)
            row += f"{format_value(count):>{value_width}}"
        print(row)
    
    # Prefill vs Decode (if available)
    has_prefill = any('prefill_phase' in m for m in metrics_list)
    if has_prefill:
        print("\n=== PREFILL vs DECODE (Autoregressive only) ===")
        
        prefill_rows = [
            ('Prefill Time', lambda m: m.get('prefill_phase', {}).get('total_time_ms', 0), 'ms'),
            ('Prefill GPU Time', lambda m: m.get('prefill_phase', {}).get('gpu_kernel_time_ms', 0), 'ms'),
            ('Prefill Kernels', lambda m: m.get('prefill_phase', {}).get('num_kernels', 0), ''),
        ]
        
        decode_rows = [
            ('Decode Time', lambda m: m.get('decode_phase', {}).get('total_time_ms', 0), 'ms'),
            ('Decode GPU Time', lambda m: m.get('decode_phase', {}).get('gpu_kernel_time_ms', 0), 'ms'),
            ('Decode Kernels', lambda m: m.get('decode_phase', {}).get('num_kernels', 0), ''),
            ('Decode Steps', lambda m: m.get('decode_phase', {}).get('num_decode_steps', 0), ''),
            ('Time per Token', lambda m: m.get('decode_phase', {}).get('avg_time_per_token_ms', 0), 'ms'),
        ]
        
        for label, getter, unit in prefill_rows + decode_rows:
            row = f"{label:<{metric_width}}"
            for metrics in metrics_list:
                try:
                    value = getter(metrics)
                    if value == 0 and 'prefill_phase' not in metrics:
                        row += f"{'N/A':>{value_width}}"
                    else:
                        row += f"{format_value(value, unit):>{value_width}}"
                except (KeyError, TypeError):
                    row += f"{'N/A':>{value_width}}"
            print(row)
    
    # Top CPU operations
    print("\n=== TOP CPU OPERATIONS ===")
    
    # Get top 5 operations from first metrics file
    if metrics_list:
        top_ops = metrics_list[0]['cpu_overhead']['top_operations'][:5]
        
        for i, op in enumerate(top_ops):
            op_name = op['name']
            print(f"\n{i+1}. {op_name}")
            
            row = f"  {'Count':<{metric_width-2}}"
            for metrics in metrics_list:
                # Find this operation in the metrics
                count = 0
                for top_op in metrics['cpu_overhead']['top_operations']:
                    if top_op['name'] == op_name:
                        count = top_op['count']
                        break
                row += f"{format_value(count):>{value_width}}"
            print(row)
            
            row = f"  {'Time':<{metric_width-2}}"
            for metrics in metrics_list:
                time_ms = 0
                for top_op in metrics['cpu_overhead']['top_operations']:
                    if top_op['name'] == op_name:
                        time_ms = top_op['total_time_ms']
                        break
                row += f"{format_value(time_ms, 'ms'):>{value_width}}"
            print(row)
    
    # Memory operations
    print("\n=== MEMORY OPERATIONS ===")
    
    mem_rows = [
        ('Host to Device', lambda m: m['memory_operations']['memory_copies'].get('host_to_device', {}).get('count', 0), ''),
        ('Device to Host', lambda m: m['memory_operations']['memory_copies'].get('device_to_host', {}).get('count', 0), ''),
        ('Device to Device', lambda m: m['memory_operations']['memory_copies'].get('device_to_device', {}).get('count', 0), ''),
        ('Memory Sets', lambda m: m['memory_operations']['memory_sets'].get('count', 0), ''),
    ]
    
    for label, getter, unit in mem_rows:
        row = f"{label:<{metric_width}}"
        for metrics in metrics_list:
            try:
                value = getter(metrics)
                row += f"{format_value(value, unit):>{value_width}}"
            except (KeyError, TypeError):
                row += f"{'0':>{value_width}}"
        print(row)
    
    print("\n" + "=" * (metric_width + value_width * len(metrics_list) + 2))


def generate_comparison_json(metrics_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Generate a structured comparison JSON."""
    
    comparison = {
        'models': [],
        'overall_comparison': {},
        'kernel_comparison': {},
        'prefill_decode_comparison': {}
    }
    
    # Extract model info
    for metrics in metrics_list:
        model_info = {
            'trace_file': metrics.get('metadata', {}).get('trace_file'),
            'model_type': metrics.get('model_type'),
            'configuration': metrics.get('configuration'),
            'device': metrics.get('configuration', {}).get('device')
        }
        comparison['models'].append(model_info)
    
    # Overall metrics comparison
    metric_keys = [
        'total_time_ms', 'gpu_kernel_time_ms', 'cpu_op_time_ms',
        'gpu_utilization_pct', 'tokens_per_second', 'num_kernels'
    ]
    
    for key in metric_keys:
        comparison['overall_comparison'][key] = [
            m['performance_summary'].get(key, None) for m in metrics_list
        ]
    
    # Kernel breakdown comparison
    all_kernel_types = set()
    for metrics in metrics_list:
        all_kernel_types.update(metrics['kernel_breakdown'].keys())
    
    for kernel_type in all_kernel_types:
        comparison['kernel_comparison'][kernel_type] = [
            m['kernel_breakdown'].get(kernel_type, {}) for m in metrics_list
        ]
    
    # Prefill/decode comparison (if available)
    if any('prefill_phase' in m for m in metrics_list):
        comparison['prefill_decode_comparison'] = {
            'prefill_time_ms': [m.get('prefill_phase', {}).get('total_time_ms', None) for m in metrics_list],
            'decode_time_ms': [m.get('decode_phase', {}).get('total_time_ms', None) for m in metrics_list],
            'decode_time_per_token_ms': [m.get('decode_phase', {}).get('avg_time_per_token_ms', None) for m in metrics_list]
        }
    
    return comparison


def main():
    if len(sys.argv) < 2:
        print("Usage: python compare_metrics.py <metrics_file1.json> <metrics_file2.json> [...]")
        print("\nExample:")
        print("  python compare_metrics.py llada_metrics.json llama3_metrics.json")
        sys.exit(1)
    
    metrics_files = sys.argv[1:]
    
    # Load all metrics
    metrics_list = []
    for file_path in metrics_files:
        if not Path(file_path).exists():
            print(f"Warning: File not found: {file_path}")
            continue
        
        try:
            metrics = load_metrics(file_path)
            metrics_list.append(metrics)
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
    
    if not metrics_list:
        print("Error: No valid metrics files loaded")
        sys.exit(1)
    
    # Print comparison
    print_comparison_table(metrics_list)
    
    # Optionally save JSON comparison
    if len(metrics_list) > 1:
        comparison = generate_comparison_json(metrics_list)
        
        output_file = 'comparison_metrics.json'
        print(f"\nSaving detailed comparison to: {output_file}")
        with open(output_file, 'w') as f:
            json.dump(comparison, f, indent=2)


if __name__ == '__main__':
    main()