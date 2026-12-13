import argparse
import json
import math
import os
import statistics
import sys
from collections import defaultdict

import numpy as np
from PIL import Image


def load_records(path):
    records = []
    with open(path, 'r', encoding='utf-8') as source:
        for line in source:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def workload_key(record):
    return json.dumps(record['workload'], ensure_ascii=True, sort_keys=True, separators=(',', ':'))


def summarize(records):
    completed = [record for record in records if record.get('status') == 'complete']
    times = [record['total_seconds'] for record in completed]
    peaks = [record['peak_vram_mb'] for record in completed if 'peak_vram_mb' in record]
    return {
        'runs': len(completed),
        'median_seconds': statistics.median(times) if times else None,
        'median_peak_vram_mb': statistics.median(peaks) if peaks else None,
    }


def compare_images(reference_path, candidate_path):
    if not os.path.isfile(reference_path) or not os.path.isfile(candidate_path):
        return None
    try:
        with Image.open(reference_path) as reference, Image.open(candidate_path) as candidate:
            if reference.size != candidate.size:
                return None
            width, height = reference.size
            # Bound temporary arrays to about half a megapixel, even for wide panoramas.
            rows = max(1, (512 * 1024) // width)
            absolute_error = squared_error = 0
            for top in range(0, height, rows):
                box = (0, top, width, min(height, top + rows))
                delta = np.array(reference.crop(box).convert('RGB'), dtype=np.int32)
                delta -= np.asarray(candidate.crop(box).convert('RGB'))
                np.abs(delta, out=delta)
                absolute_error += int(delta.sum(dtype=np.int64))
                np.square(delta, out=delta)
                squared_error += int(delta.sum(dtype=np.int64))
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        print(f'Skipping image comparison for {reference_path} and {candidate_path}: {exc}', file=sys.stderr)
        return None
    count = width * height * 3
    mse = squared_error / count
    return {
        'mae': absolute_error / count,
        'psnr': float('inf') if mse == 0 else 20.0 * math.log10(255.0 / math.sqrt(mse)),
    }


def compare(records, baseline_label, candidate_label):
    baseline = [record for record in records if record.get('label') == baseline_label]
    candidate = [record for record in records if record.get('label') == candidate_label]
    baseline_summary = summarize(baseline)
    candidate_summary = summarize(candidate)

    def completed_by_workload(runs):
        groups = defaultdict(list)
        for run in runs:
            if run.get('status') == 'complete' and run.get('workload'):
                groups[workload_key(run)].append(run)
        return groups

    baseline_groups = completed_by_workload(baseline)
    candidate_groups = completed_by_workload(candidate)
    speedups = []
    image_scores = []
    for key in baseline_groups.keys() & candidate_groups.keys():
        references, candidates = baseline_groups[key], candidate_groups[key]
        before = statistics.median(run['total_seconds'] for run in references)
        after = statistics.median(run['total_seconds'] for run in candidates)
        if before > 0 and after > 0:
            speedups.append(before / after)

    for record in candidate:
        if record.get('status') != 'complete' or not record.get('workload'):
            continue
        references = baseline_groups.get(workload_key(record))
        if references:
            for reference_image, candidate_image in zip(references[-1].get('images', []), record.get('images', [])):
                score = compare_images(reference_image['path'], candidate_image['path'])
                if score is not None:
                    image_scores.append(score)

    speedup = statistics.median(speedups) if speedups else None
    return baseline_summary, candidate_summary, speedup, image_scores


def main():
    parser = argparse.ArgumentParser(description='Compare Fooocus performance benchmark runs.')
    parser.add_argument('log', help='JSONL file written by --performance-log.')
    parser.add_argument('--baseline', required=True, help='Baseline run label.')
    parser.add_argument('--candidate', required=True, help='Candidate run label.')
    args = parser.parse_args()

    baseline, candidate, speedup, image_scores = compare(
        load_records(args.log), args.baseline, args.candidate)
    print(f'Baseline:  {baseline}')
    print(f'Candidate: {candidate}')
    print(f'Speedup:   {speedup:.3f}x (median across matched workloads)' if speedup is not None
          else 'Speedup:   unavailable (no matched workloads with positive timings)')
    if image_scores:
        print(f'Image MAE: {statistics.median(score["mae"] for score in image_scores):.4f}')
        print(f'Image PSNR: {statistics.median(score["psnr"] for score in image_scores):.2f} dB')


if __name__ == '__main__':
    main()
