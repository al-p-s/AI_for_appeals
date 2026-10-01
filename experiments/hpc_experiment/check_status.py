import json
from pathlib import Path

ckpt_path = Path("experiments/hpc_experiment/results/synthetic_checkpoint.json")
if not ckpt_path.exists():
    print("No checkpoint yet.")
else:
    data = json.load(open(ckpt_path, encoding="utf-8"))
    print(f"Total completed: {len(data)} / 1590 ({len(data)/1590*100:.1f}%)")
    styles = {}
    for r in data:
        st = r.get("meta", {}).get("style", "unknown")
        styles[st] = styles.get(st, 0) + 1
    print("Styles breakdown:")
    for s, c in sorted(styles.items(), key=lambda x: -x[1]):
        print(f"  {s}: {c} ({c/len(data)*100:.1f}%)")
    print("\nLast 3 generated samples:")
    lines = []
    for i, r in enumerate(data[-3:], 1):
        lines.append(f"--- Sample {len(data)-3+i} [{r.get('meta',{}).get('style')}] ---")
        lines.append(f"L4: {r['true_l4']}")
        lines.append(f"Summary: {r['summary']}\n")
    Path("experiments/hpc_experiment/results/latest_sample_preview.txt").write_text("\n".join(lines), encoding="utf-8")
    print("Saved preview to experiments/hpc_experiment/results/latest_sample_preview.txt")
