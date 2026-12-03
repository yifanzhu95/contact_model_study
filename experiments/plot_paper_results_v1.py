"""Render the approved v1 paper figures; original plotting code is retained.

Run from any directory: python experiments/plot_paper_results_v1.py
"""
from pathlib import Path
import argparse


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure',choices=['all','contact','period','regret','sources'],default='all')
    parser.add_argument('--output-dir',type=Path,default=None)
    parser.add_argument('--overwrite',action='store_true',help='Allow regeneration of existing v1 outputs.')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    out=(args.output_dir or root/'paper_res/plots').resolve()
    selected=['contact','period','regret','sources'] if args.figure=='all' else [args.figure]
    stems={'contact':'contact_param_sweep_v1','period':'period_sweep_heatmaps_v1','regret':'regret_summary_T0.1_v1','sources':'sr_sources_T0.1_v1'}
    if not args.overwrite:
        existing=[str(out/(stems[key]+ext)) for key in selected
                  for ext in ['.pdf','.png','_manifest.json','_caption.txt']
                  if (out/(stems[key]+ext)).exists()]
        if existing:
            parser.error('Outputs already exist; select another --output-dir or use --overwrite: '+', '.join(existing))
    if 'contact' in selected:
        from paper_figures_v1.contact_param_sweep_v1 import render
        render(root,out)
    if 'period' in selected:
        from paper_figures_v1.period_sweep_heatmaps_v1 import render
        render(root,out)

    if 'regret' in selected:
        from paper_figures_v1.regret_summary_v1 import render
        render(root,out)

    if 'sources' in selected:
        from paper_figures_v1.sr_sources_v1 import render
        render(root,out)


if __name__=='__main__':
    main()
