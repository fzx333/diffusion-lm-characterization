#!/usr/bin/env python3
"""
PyTorch Profiler Trace Analysis Script

Extracts comprehensive performance metrics from PyTorch profiler traces
for both diffusion (LLaDA) and autoregressive (LLaMA) language models.

Usage:
    python extract_trace_metrics.py <trace_file.json>
    
Output:
    Creates a JSON file with extracted metrics in the same directory as the input.
"""

import json
import sys
import os
import re
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Any, Tuple, Optional


class TraceAnalyzer:
    """Analyzes PyTorch profiler traces and extracts performance metrics."""
    
    def __init__(self, trace_path: str):
        self.trace_path = trace_path
        self.trace_data = None
        self.events = []
        self.model_type = None  # 'diffusion' or 'autoregressive'
        
    def load_trace(self):
        """Load the trace JSON file."""
        print(f"Loading trace from: {self.trace_path}")
        with open(self.trace_path, 'r') as f:
            self.trace_data = json.load(f)
        self.events = self.trace_data.get('traceEvents', [])
        print(f"  Loaded {len(self.events)} events")
        
    def detect_model_type(self) -> str:
        """Detect if this is a diffusion or autoregressive model."""
        # Look for model-specific markers in event names
        for event in self.events[:1000]:  # Check first 1000 events
            name = event.get('name', '')
            if 'LLaDA' in name or 'llada' in name.lower():
                return 'diffusion'
            elif 'Llama' in name or 'GPT' in name or 'Mistral' in name:
                return 'autoregressive'
        
        # Fallback: check if there are multiple passes through layers
        decoder_layers = [e for e in self.events if 'DecoderLayer' in e.get('name', '') or 'Block' in e.get('name', '')]
        if decoder_layers:
            # Count unique layer indices
            layer_indices = set()
            for layer in decoder_layers:
                match = re.search(r'_(\d+)$', layer.get('name', ''))
                if match:
                    layer_indices.add(match.group(1))
            
            # Count total invocations vs unique layers
            if len(decoder_layers) > len(layer_indices) * 1.5:
                return 'autoregressive'  # Multiple passes suggest autoregressive
        
        return 'unknown'
    
    def extract_metadata(self) -> Dict[str, Any]:
        """Extract trace metadata."""
        metadata = {
            'trace_file': os.path.basename(self.trace_path),
            'schema_version': self.trace_data.get('schemaVersion'),
            'device_properties': self.trace_data.get('deviceProperties', [{}])[0] if self.trace_data.get('deviceProperties') else {},
            'cuda_version': self.trace_data.get('cuda_runtime_version'),
            'profiler_version': self.trace_data.get('cupti_version'),
        }
        return metadata
    
    def extract_configuration(self) -> Dict[str, Any]:
        """Extract model configuration from trace name and annotations."""
        config = {}
        
        # Parse from user annotation
        user_annots = [e for e in self.events if 'GENERATE' in e.get('name', '') and 
                      e.get('cat') in ['user_annotation', 'gpu_user_annotation']]
        
        if user_annots:
            annot_name = user_annots[0].get('name', '')
            # Parse pattern like: LLADA_GENERATE::llada_8b_instruct_bs1_in128_out128_steps2_blk128_bfloat16
            
            # Extract batch size
            bs_match = re.search(r'bs(\d+)', annot_name)
            if bs_match:
                config['batch_size'] = int(bs_match.group(1))
            
            # Extract input length
            in_match = re.search(r'in(\d+)', annot_name)
            if in_match:
                config['input_length'] = int(in_match.group(1))
            
            # Extract output length
            out_match = re.search(r'out(\d+)', annot_name)
            if out_match:
                config['output_length'] = int(out_match.group(1))
            
            # Extract steps (for diffusion models)
            steps_match = re.search(r'steps(\d+)', annot_name)
            if steps_match:
                config['num_denoising_steps'] = int(steps_match.group(1))
            
            # Extract block size
            blk_match = re.search(r'blk(\d+)', annot_name)
            if blk_match:
                config['block_size'] = int(blk_match.group(1))
            
            # Extract precision
            if 'bfloat16' in annot_name:
                config['precision'] = 'bfloat16'
            elif 'float16' in annot_name or 'fp16' in annot_name:
                config['precision'] = 'float16'
            elif 'float32' in annot_name or 'fp32' in annot_name:
                config['precision'] = 'float32'
        
        # Add device info
        device_props = self.trace_data.get('deviceProperties', [{}])
        if device_props:
            device = device_props[0]
            config['device'] = f"{device.get('name', 'Unknown')} {device.get('totalGlobalMem', 0) // (1024**3)}GB"
        
        return config
    
    def categorize_kernel(self, kernel_name: str) -> str:
        """Categorize a kernel by its name."""
        name_lower = kernel_name.lower()
        
        # GEMM/GEMV
        if any(pattern in name_lower for pattern in ['gemm', 'cutlass', 'ampere_sgemm', 'ampere_bf16', 
                                                       'ampere_fp16', 'sm80_xmma', 'sm90_xmma', 'nvjet_tst']):
            return 'GEMM'
        
        # Attention kernels
        if any(pattern in name_lower for pattern in ['flash', 'fmha', 'attention', 'fused_attention']):
            return 'Attention'
        
        # Elementwise operations
        if any(pattern in name_lower for pattern in ['elementwise', 'vectorized', 'unrolled_elementwise']):
            return 'Elementwise'
        
        # Reduction operations
        if 'reduce' in name_lower:
            return 'Reduction'
        
        # Normalization
        if any(pattern in name_lower for pattern in ['layernorm', 'rmsnorm', 'batchnorm', 'groupnorm']):
            return 'Normalization'
        
        # Softmax
        if 'softmax' in name_lower:
            return 'Softmax'
        
        # Memory operations
        if any(pattern in name_lower for pattern in ['copy', 'cat', 'catarraybatched', 'gather', 'scatter']):
            return 'Memory'
        
        # Everything else
        return 'Other'
    
    def extract_kernel_breakdown(self) -> Dict[str, Dict[str, Any]]:
        """Extract and categorize all kernel executions."""
        kernel_events = [e for e in self.events if e.get('cat') == 'kernel']
        
        breakdown = defaultdict(lambda: {'count': 0, 'total_time_us': 0, 'durations': []})
        
        for event in kernel_events:
            category = self.categorize_kernel(event.get('name', ''))
            dur = event.get('dur', 0)  # Duration in microseconds
            
            breakdown[category]['count'] += 1
            breakdown[category]['total_time_us'] += dur
            breakdown[category]['durations'].append(dur)
        
        # Calculate derived metrics
        total_kernel_time = sum(info['total_time_us'] for info in breakdown.values())
        
        result = {}
        for category, info in breakdown.items():
            result[category] = {
                'count': info['count'],
                'total_time_ms': info['total_time_us'] / 1000,
                'avg_time_us': info['total_time_us'] / info['count'] if info['count'] > 0 else 0,
                'percent_of_gpu_time': (info['total_time_us'] / total_kernel_time * 100) if total_kernel_time > 0 else 0,
            }
        
        return result
    
    def extract_memory_operations(self) -> Dict[str, Any]:
        """Extract memory transfer operations."""
        memcpy_events = [e for e in self.events if e.get('cat') == 'gpu_memcpy']
        memset_events = [e for e in self.events if e.get('cat') == 'gpu_memset']
        
        memcpy_breakdown = defaultdict(lambda: {'count': 0, 'total_time_us': 0})
        
        for event in memcpy_events:
            name = event.get('name', '')
            dur = event.get('dur', 0)
            
            if 'HtoD' in name:
                direction = 'host_to_device'
            elif 'DtoH' in name:
                direction = 'device_to_host'
            elif 'DtoD' in name:
                direction = 'device_to_device'
            else:
                direction = 'other'
            
            memcpy_breakdown[direction]['count'] += 1
            memcpy_breakdown[direction]['total_time_us'] += dur
        
        result = {
            'memory_copies': {},
            'memory_sets': {
                'count': len(memset_events),
                'total_time_ms': sum(e.get('dur', 0) for e in memset_events) / 1000
            }
        }
        
        for direction, info in memcpy_breakdown.items():
            result['memory_copies'][direction] = {
                'count': info['count'],
                'total_time_ms': info['total_time_us'] / 1000
            }
        
        return result
    
    def extract_cpu_overhead(self) -> Dict[str, Any]:
        """Extract CPU overhead metrics."""
        cpu_ops = [e for e in self.events if e.get('cat') == 'cpu_op']
        cuda_runtime = [e for e in self.events if e.get('cat') == 'cuda_runtime']
        
        # Aggregate CPU operations
        cpu_op_breakdown = defaultdict(lambda: {'count': 0, 'total_time_us': 0})
        
        for event in cpu_ops:
            name = event.get('name', '')
            dur = event.get('dur', 0)
            cpu_op_breakdown[name]['count'] += 1
            cpu_op_breakdown[name]['total_time_us'] += dur
        
        # Get top 20 operations by duration
        top_operations = sorted(
            [(name, info) for name, info in cpu_op_breakdown.items()],
            key=lambda x: x[1]['total_time_us'],
            reverse=True
        )[:20]
        
        top_ops_list = []
        for name, info in top_operations:
            top_ops_list.append({
                'name': name,
                'count': info['count'],
                'total_time_ms': info['total_time_us'] / 1000,
                'avg_time_us': info['total_time_us'] / info['count'] if info['count'] > 0 else 0
            })
        
        # CUDA runtime breakdown
        cuda_runtime_breakdown = defaultdict(lambda: {'count': 0, 'total_time_us': 0})
        
        for event in cuda_runtime:
            name = event.get('name', '')
            dur = event.get('dur', 0)
            cuda_runtime_breakdown[name]['count'] += 1
            cuda_runtime_breakdown[name]['total_time_us'] += dur
        
        cuda_runtime_summary = {}
        for name, info in cuda_runtime_breakdown.items():
            cuda_runtime_summary[name] = {
                'count': info['count'],
                'total_time_ms': info['total_time_us'] / 1000
            }
        
        total_cpu_time = sum(e.get('dur', 0) for e in cpu_ops) / 1000  # ms
        total_cuda_runtime = sum(e.get('dur', 0) for e in cuda_runtime) / 1000  # ms
        
        return {
            'total_cpu_op_time_ms': total_cpu_time,
            'total_cuda_runtime_time_ms': total_cuda_runtime,
            'num_cpu_ops': len(cpu_ops),
            'num_cuda_runtime_calls': len(cuda_runtime),
            'top_operations': top_ops_list,
            'cuda_runtime_breakdown': cuda_runtime_summary,
            'avg_kernel_launch_overhead_us': (total_cuda_runtime * 1000) / len(cuda_runtime) if len(cuda_runtime) > 0 else 0
        }
    
    def build_module_hierarchy(self) -> List[Dict[str, Any]]:
        """Build a timeline of nn.Module executions."""
        module_events = [e for e in self.events if 'nn.Module' in e.get('name', '')]
        
        # Sort by timestamp
        module_events_sorted = sorted(module_events, key=lambda x: x.get('ts', 0))
        
        modules = []
        for event in module_events_sorted:
            name = event.get('name', '')
            # Extract module type (e.g., "nn.Module: Linear_123" -> "Linear")
            if ': ' in name:
                module_type = name.split(': ')[1].split('_')[0]
                module_id = name.split(': ')[1]
            else:
                module_type = 'Unknown'
                module_id = name
            
            modules.append({
                'name': module_id,
                'type': module_type,
                'start_ts': event.get('ts', 0),
                'end_ts': event.get('ts', 0) + event.get('dur', 0),
                'duration_ms': event.get('dur', 0) / 1000
            })
        
        return modules
    
    def associate_kernels_with_layers(self) -> Dict[str, Any]:
        """Associate kernel executions with transformer layers using correlation IDs and Python call stack.
        
        Uses the correlation chain: CPU Op (External id) -> Launch Event -> GPU Kernel
        Then uses Python parent id to find the appropriate grouping level (direct children of module.forward).
        """
        
        # Get all kernel launch events with both correlation and External id
        launch_events = []
        for e in self.events:
            name = e.get('name', '')
            if 'Launch' in name or 'launch' in name.lower():
                if e.get('cat') in ['cuda_runtime', 'cuda_driver']:
                    if 'correlation' in e.get('args', {}) and 'External id' in e.get('args', {}):
                        launch_events.append(e)
        
        if not launch_events:
            print("  Warning: No launch events found - cannot associate kernels with layers")
            return {}
        
        # Build mappings
        # correlation -> kernel
        kernel_events = [e for e in self.events if e.get('cat') == 'kernel']
        correlation_to_kernel = {}
        for kernel in kernel_events:
            corr = kernel.get('args', {}).get('correlation')
            if corr is not None:
                correlation_to_kernel[corr] = kernel
        
        # External id -> CPU op
        cpu_ops = [e for e in self.events if e.get('cat') == 'cpu_op']
        extid_to_cpuop = {}
        for op in cpu_ops:
            ext_id = op.get('args', {}).get('External id')
            if ext_id is not None:
                if ext_id not in extid_to_cpuop:
                    extid_to_cpuop[ext_id] = []
                extid_to_cpuop[ext_id].append(op)
        
        # Build Python id -> event mapping for call stack traversal
        python_id_to_event = {}
        for e in self.events:
            if e.get('cat') == 'python_function':
                pid = e.get('args', {}).get('Python id')
                if pid is not None:
                    python_id_to_event[pid] = e
        
        # Find the appropriate grouping level for each CPU op
        # Strategy: Find Python events containing the CPU op, then find the right level
        def find_grouping_event(cpu_op):
            """Find the appropriate Python function/module to group this CPU op under.
            
            We want to find direct children of a module's forward function.
            The pattern is typically: Module -> _call_impl -> forward -> [our level]
            """
            cpu_op_ts = cpu_op.get('ts', 0)
            
            # Find all Python events containing this timestamp
            containing_events = []
            for e in self.events:
                if e.get('cat') == 'python_function':
                    e_start = e.get('ts', 0)
                    e_end = e_start + e.get('dur', 0)
                    if e_start <= cpu_op_ts <= e_end:
                        containing_events.append(e)
            
            # Sort by duration (smallest = innermost)
            containing_events.sort(key=lambda x: x.get('dur', 0))
            
            if not containing_events:
                return None
            
            # Strategy: Find the innermost Python function that:
            # 1. Is either an nn.Module OR
            # 2. Is a function whose parent is a "forward" function
            # This gives us the direct children of module.forward()
            
            for event in containing_events:
                name = event.get('name', '')
                parent_id = event.get('args', {}).get('Python parent id')
                
                # Check if this is an nn.Module
                if 'nn.Module' in name:
                    return event
                
                # Check if parent is a forward function
                if parent_id is not None:
                    parent_event = python_id_to_event.get(parent_id)
                    if parent_event:
                        parent_name = parent_event.get('name', '')
                        # If parent is forward, this is a direct child - good grouping level
                        if 'forward' in parent_name.lower() and '.py' in parent_name:
                            return event
            
            # Fallback: return innermost containing event
            return containing_events[0] if containing_events else None
        
        # Associate kernels with their grouping events
        kernel_to_group = {}
        kernel_to_cpuop = {}
        
        for launch in launch_events:
            ext_id = launch.get('args', {}).get('External id')
            correlation = launch.get('args', {}).get('correlation')
            
            # Find the kernel via correlation
            kernel = correlation_to_kernel.get(correlation)
            if not kernel:
                continue
            
            # Find the CPU op via External id
            cpu_ops_list = extid_to_cpuop.get(ext_id, [])
            if not cpu_ops_list:
                continue
            
            cpu_op = cpu_ops_list[0]
            
            # Find the grouping event for this CPU op
            group_event = find_grouping_event(cpu_op)
            
            if group_event:
                kernel_id = id(kernel)
                kernel_to_group[kernel_id] = group_event
                kernel_to_cpuop[kernel_id] = cpu_op
        
        # Group kernels by their grouping event
        event_kernel_groups = {}
        for kernel in kernel_events:
            kernel_id = id(kernel)
            if kernel_id in kernel_to_group:
                group_event = kernel_to_group[kernel_id]
                group_name = group_event.get('name', '')
                
                # Create a unique key for this event instance
                # Use Python id to distinguish different instances
                python_id = group_event.get('args', {}).get('Python id')
                group_key = f"{group_name}#{python_id}"
                
                if group_key not in event_kernel_groups:
                    event_kernel_groups[group_key] = {
                        'event': group_event,
                        'name': group_name,
                        'kernels': [],
                        'cpu_ops': []
                    }
                
                event_kernel_groups[group_key]['kernels'].append(kernel)
                if kernel_id in kernel_to_cpuop:
                    event_kernel_groups[group_key]['cpu_ops'].append(kernel_to_cpuop[kernel_id])
        
        # Build layer breakdown
        layer_breakdown = []
        for group_key, group in event_kernel_groups.items():
            kernels = group['kernels']
            event = group['event']
            name = group['name']
            
            # Determine layer type
            if 'nn.Module' in name:
                layer_type = name.split(': ')[1].split('_')[0] if ': ' in name else 'Unknown'
            elif '.py' in name and ': ' in name:
                layer_type = name.split(': ')[1]  # Function name
            else:
                layer_type = 'Unknown'
            
            # Categorize kernels
            kernel_breakdown = {}
            for kernel in kernels:
                category = self.categorize_kernel(kernel.get('name', ''))
                if category not in kernel_breakdown:
                    kernel_breakdown[category] = {'count': 0, 'time_ms': 0}
                kernel_breakdown[category]['count'] += 1
                kernel_breakdown[category]['time_ms'] += kernel.get('dur', 0) / 1000
            
            layer_breakdown.append({
                'layer_name': name,
                'layer_type': layer_type,
                'duration_ms': event.get('dur', 0) / 1000,
                'num_kernels': len(kernels),
                'kernel_breakdown': kernel_breakdown
            })
        
        # Aggregate statistics by layer type
        layer_types = {}
        for layer in layer_breakdown:
            layer_type = layer['layer_type']
            if layer_type not in layer_types:
                layer_types[layer_type] = {
                    'count': 0,
                    'total_time_ms': 0,
                    'total_kernels': 0,
                    'durations': []
                }
            
            layer_types[layer_type]['count'] += 1
            layer_types[layer_type]['total_time_ms'] += layer['duration_ms']
            layer_types[layer_type]['total_kernels'] += layer['num_kernels']
            layer_types[layer_type]['durations'].append(layer['duration_ms'])
        
        # Calculate statistics
        layer_stats = {}
        for layer_type, info in layer_types.items():
            durations = info['durations']
            layer_stats[layer_type] = {
                'count': info['count'],
                'total_time_ms': info['total_time_ms'],
                'avg_time_ms': info['total_time_ms'] / info['count'] if info['count'] > 0 else 0,
                'min_time_ms': min(durations) if durations else 0,
                'max_time_ms': max(durations) if durations else 0,
                'avg_kernels_per_layer': info['total_kernels'] / info['count'] if info['count'] > 0 else 0
            }
        
        return {
            'association_method': 'correlation_based_with_python_stack',
            'num_kernels_associated': len(kernel_to_group),
            'num_total_kernels': len(kernel_events),
            'association_coverage_pct': (len(kernel_to_group) / len(kernel_events) * 100) if len(kernel_events) > 0 else 0,
            'num_groups': len(event_kernel_groups),
            'layer_statistics': layer_stats,
            'per_layer_details': layer_breakdown
        }
    
    def separate_prefill_decode(self) -> Tuple[Optional[float], Optional[Dict], Optional[Dict]]:
        """Separate prefill and decode phases for autoregressive models."""
        if self.model_type != 'autoregressive':
            return None, None, None
        
        # Get decoder layer invocations
        decoder_blocks = [e for e in self.events if any(pattern in e.get('name', '') 
                         for pattern in ['DecoderLayer', 'Block', 'TransformerBlock'])]
        
        if not decoder_blocks:
            return None, None, None
        
        # Sort by timestamp
        decoder_blocks_sorted = sorted(decoder_blocks, key=lambda x: x.get('ts', 0))
        
        # Count invocations per unique layer
        layer_invocations = defaultdict(list)
        for block in decoder_blocks_sorted:
            # Extract layer index
            match = re.search(r'_(\d+)$', block.get('name', ''))
            if match:
                layer_idx = match.group(1)
                layer_invocations[layer_idx].append(block)
        
        if not layer_invocations:
            return None, None, None
        
        # Determine number of unique layers
        num_layers = len(layer_invocations)
        
        # The first num_layers invocations are prefill, rest are decode
        prefill_blocks = decoder_blocks_sorted[:num_layers]
        decode_blocks = decoder_blocks_sorted[num_layers:]
        
        if not prefill_blocks:
            return None, None, None
        
        # Find the timestamp boundary
        boundary_ts = prefill_blocks[-1].get('ts', 0) + prefill_blocks[-1].get('dur', 0)
        
        # Get all events (kernels, cpu_ops) before and after boundary
        kernel_events = [e for e in self.events if e.get('cat') == 'kernel']
        cpu_ops = [e for e in self.events if e.get('cat') == 'cpu_op']
        
        # Separate kernels
        prefill_kernels = [k for k in kernel_events if k.get('ts', 0) < boundary_ts]
        decode_kernels = [k for k in kernel_events if k.get('ts', 0) >= boundary_ts]
        
        # Separate CPU ops
        prefill_cpu_ops = [op for op in cpu_ops if op.get('ts', 0) < boundary_ts]
        decode_cpu_ops = [op for op in cpu_ops if op.get('ts', 0) >= boundary_ts]
        
        # Calculate metrics for prefill
        prefill_metrics = {
            'total_time_ms': (boundary_ts - prefill_blocks[0].get('ts', 0)) / 1000,
            'num_layers_invoked': len(prefill_blocks),
            'gpu_kernel_time_ms': sum(k.get('dur', 0) for k in prefill_kernels) / 1000,
            'num_kernels': len(prefill_kernels),
            'cpu_op_time_ms': sum(op.get('dur', 0) for op in prefill_cpu_ops) / 1000,
            'num_cpu_ops': len(prefill_cpu_ops),
        }
        
        # Kernel breakdown for prefill
        prefill_kernel_breakdown = defaultdict(lambda: {'count': 0, 'time_us': 0})
        for kernel in prefill_kernels:
            category = self.categorize_kernel(kernel.get('name', ''))
            prefill_kernel_breakdown[category]['count'] += 1
            prefill_kernel_breakdown[category]['time_us'] += kernel.get('dur', 0)
        
        prefill_metrics['kernel_breakdown'] = {
            cat: {
                'count': info['count'],
                'total_time_ms': info['time_us'] / 1000,
                'avg_time_us': info['time_us'] / info['count'] if info['count'] > 0 else 0
            }
            for cat, info in prefill_kernel_breakdown.items()
        }
        
        # Calculate metrics for decode
        if decode_blocks:
            decode_end_ts = decode_blocks[-1].get('ts', 0) + decode_blocks[-1].get('dur', 0)
            decode_metrics = {
                'total_time_ms': (decode_end_ts - boundary_ts) / 1000,
                'num_layers_invoked': len(decode_blocks),
                'num_decode_steps': len(decode_blocks) // num_layers if num_layers > 0 else 0,
                'gpu_kernel_time_ms': sum(k.get('dur', 0) for k in decode_kernels) / 1000,
                'num_kernels': len(decode_kernels),
                'cpu_op_time_ms': sum(op.get('dur', 0) for op in decode_cpu_ops) / 1000,
                'num_cpu_ops': len(decode_cpu_ops),
            }
            
            # Kernel breakdown for decode
            decode_kernel_breakdown = defaultdict(lambda: {'count': 0, 'time_us': 0})
            for kernel in decode_kernels:
                category = self.categorize_kernel(kernel.get('name', ''))
                decode_kernel_breakdown[category]['count'] += 1
                decode_kernel_breakdown[category]['time_us'] += kernel.get('dur', 0)
            
            decode_metrics['kernel_breakdown'] = {
                cat: {
                    'count': info['count'],
                    'total_time_ms': info['time_us'] / 1000,
                    'avg_time_us': info['time_us'] / info['count'] if info['count'] > 0 else 0
                }
                for cat, info in decode_kernel_breakdown.items()
            }
        else:
            decode_metrics = None
        
        return boundary_ts, prefill_metrics, decode_metrics
    
    def extract_overall_metrics(self) -> Dict[str, Any]:
        """Extract overall performance metrics."""
        # Find the main user annotation for total time
        user_annots = [e for e in self.events if 'GENERATE' in e.get('name', '') and 
                      e.get('cat') == 'user_annotation']
        
        total_time_ms = 0
        if user_annots:
            total_time_ms = user_annots[0].get('dur', 0) / 1000
        
        # Calculate component times
        kernel_events = [e for e in self.events if e.get('cat') == 'kernel']
        cpu_ops = [e for e in self.events if e.get('cat') == 'cpu_op']
        cuda_runtime = [e for e in self.events if e.get('cat') == 'cuda_runtime']
        
        gpu_kernel_time_ms = sum(e.get('dur', 0) for e in kernel_events) / 1000
        cpu_op_time_ms = sum(e.get('dur', 0) for e in cpu_ops) / 1000
        cuda_runtime_time_ms = sum(e.get('dur', 0) for e in cuda_runtime) / 1000
        
        # Calculate utilization
        gpu_utilization_pct = (gpu_kernel_time_ms / total_time_ms * 100) if total_time_ms > 0 else 0
        
        metrics = {
            'total_time_ms': total_time_ms,
            'gpu_kernel_time_ms': gpu_kernel_time_ms,
            'cpu_op_time_ms': cpu_op_time_ms,
            'cuda_runtime_time_ms': cuda_runtime_time_ms,
            'gpu_utilization_pct': gpu_utilization_pct,
            'num_kernels': len(kernel_events),
            'num_cpu_ops': len(cpu_ops),
            'num_cuda_runtime_calls': len(cuda_runtime)
        }
        
        # Add throughput metrics if we have configuration
        return metrics
    
    def analyze(self) -> Dict[str, Any]:
        """Run full analysis and return extracted metrics."""
        self.load_trace()
        self.model_type = self.detect_model_type()
        
        print(f"  Detected model type: {self.model_type}")
        
        print("Extracting metrics...")
        print("  - Metadata and configuration")
        metadata = self.extract_metadata()
        configuration = self.extract_configuration()
        
        print("  - Overall performance metrics")
        overall_metrics = self.extract_overall_metrics()
        
        print("  - Kernel breakdown")
        kernel_breakdown = self.extract_kernel_breakdown()
        
        print("  - Memory operations")
        memory_ops = self.extract_memory_operations()
        
        print("  - CPU overhead")
        cpu_overhead = self.extract_cpu_overhead()
        
        print("  - Layer-kernel associations")
        layer_breakdown = self.associate_kernels_with_layers()
        
        # Add throughput metrics
        if configuration.get('input_length') and configuration.get('output_length'):
            total_tokens = configuration['input_length'] + configuration['output_length']
            if overall_metrics['total_time_ms'] > 0:
                overall_metrics['tokens_per_second'] = (total_tokens / overall_metrics['total_time_ms']) * 1000
                overall_metrics['ms_per_token'] = overall_metrics['total_time_ms'] / total_tokens
        
        result = {
            'metadata': metadata,
            'configuration': configuration,
            'model_type': self.model_type,
            'performance_summary': overall_metrics,
            'kernel_breakdown': kernel_breakdown,
            'memory_operations': memory_ops,
            'cpu_overhead': cpu_overhead,
            'layer_breakdown': layer_breakdown if layer_breakdown else None
        }
        
        # Add prefill/decode separation for autoregressive models
        if self.model_type == 'autoregressive':
            print("  - Separating prefill vs decode phases")
            boundary_ts, prefill_metrics, decode_metrics = self.separate_prefill_decode()
            if prefill_metrics:
                result['prefill_phase'] = prefill_metrics
            if decode_metrics:
                result['decode_phase'] = decode_metrics
                result['decode_phase']['avg_time_per_token_ms'] = (
                    decode_metrics['total_time_ms'] / decode_metrics['num_decode_steps']
                    if decode_metrics.get('num_decode_steps', 0) > 0 else 0
                )
        
        return result


def process_single_trace(trace_file: str, output_dir: Path) -> bool:
    """
    Process a single trace file and write metrics to output_dir.
    Returns True if processed, False if skipped or failed.
    """
    input_path = Path(trace_file)
    output_filename = input_path.stem + '_metrics.json'
    output_path = output_dir / output_filename

    # Skip if output already exists
    if output_path.exists():
        print(f"  [SKIP] Output already exists: {output_path}")
        return False

    analyzer = TraceAnalyzer(trace_file)
    try:
        results = analyzer.analyze()

        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n  Saving results to: {output_path}")
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"  Model type: {results['model_type']}")
        print(f"  Total time: {results['performance_summary']['total_time_ms']:.2f} ms")
        print(f"  GPU utilization: {results['performance_summary']['gpu_utilization_pct']:.1f}%")
        print(f"  Kernel launches: {results['performance_summary']['num_kernels']}")

        if 'tokens_per_second' in results['performance_summary']:
            print(f"  Throughput: {results['performance_summary']['tokens_per_second']:.1f} tokens/sec")

        if results['model_type'] == 'autoregressive' and 'prefill_phase' in results:
            print(f"  Prefill time: {results['prefill_phase']['total_time_ms']:.2f} ms")
            if 'decode_phase' in results:
                print(f"  Decode time: {results['decode_phase']['total_time_ms']:.2f} ms")
                print(f"  Avg per decode step: {results['decode_phase']['avg_time_per_token_ms']:.2f} ms/token")

        return True

    except Exception as e:
        print(f"  [ERROR] Failed to process {trace_file}: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Extract metrics from PyTorch profiler traces. "
                    "Operates in single-file mode or batch mode over a model root directory."
    )
    parser.add_argument(
        'input',
        help="Either a single trace .json file, or the root directory containing "
             "model subdirectories (e.g. /bigtemp/fjy3ws/diffusion_models/)."
    )
    parser.add_argument(
        '--traces-subdir',
        default='traces',
        help="Name of the subdirectory inside each model folder that holds trace files "
             "(default: 'traces')."
    )
    parser.add_argument(
        '--output-subdir',
        default='extracted_metrics',
        help="Name of the subdirectory inside each model folder where metrics are written "
             "(default: 'extracted_metrics')."
    )
    args = parser.parse_args()

    input_path = Path(args.input)

    # ------------------------------------------------------------------ #
    # Single-file mode (original behaviour)                               #
    # ------------------------------------------------------------------ #
    if input_path.is_file():
        if not input_path.suffix == '.json':
            print(f"Error: Expected a .json trace file, got: {input_path}")
            sys.exit(1)
        output_dir = input_path.parent
        if not os.access(output_dir, os.W_OK):
            output_dir = Path('/mnt/user-data/outputs')
        process_single_trace(str(input_path), output_dir)
        return

    # ------------------------------------------------------------------ #
    # Batch mode: walk all model subdirectories under input_path          #
    # ------------------------------------------------------------------ #
    if not input_path.is_dir():
        print(f"Error: Path does not exist or is not a file/directory: {input_path}")
        sys.exit(1)

    # Collect all (trace_file, output_dir) pairs first so we can report totals
    jobs = []
    for model_dir in sorted(input_path.iterdir()):
        if not model_dir.is_dir():
            continue
        traces_dir = model_dir / args.traces_subdir
        if not traces_dir.is_dir():
            continue
        trace_files = sorted(traces_dir.glob('*.json'))
        if not trace_files:
            continue
        output_dir = model_dir / args.output_subdir
        for tf in trace_files:
            jobs.append((tf, output_dir))

    if not jobs:
        print(f"No trace files found under '{input_path}' "
              f"(looking for */{args.traces_subdir}/*.json).")
        sys.exit(0)

    print(f"Found {len(jobs)} trace file(s) across "
          f"{len(set(str(j[1]) for j in jobs))} model(s).\n")

    processed = skipped = failed = 0
    current_output_dir = None

    for trace_file, output_dir in jobs:
        # Print a header whenever we move to a new model
        if output_dir != current_output_dir:
            current_output_dir = output_dir
            model_name = output_dir.parent.name
            print(f"\n{'='*60}")
            print(f"Model: {model_name}")
            print(f"  traces  -> {output_dir.parent / args.traces_subdir}")
            print(f"  metrics -> {output_dir}")
            print(f"{'='*60}")

        print(f"\nProcessing: {trace_file.name}", flush=True)
        result = process_single_trace(str(trace_file), output_dir)
        if result is True:
            processed += 1
        elif result is False:
            output_file = output_dir / (trace_file.stem + '_metrics.json')
            if output_file.exists():
                skipped += 1
            else:
                failed += 1

    # Final summary
    print(f"\n{'='*60}")
    print(f"Batch processing complete.")
    print(f"  Processed : {processed}")
    print(f"  Skipped   : {skipped}  (output already existed)")
    print(f"  Failed    : {failed}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()