"""Build report tables and a timing-based plan from completed, measured pilots."""
from __future__ import annotations
import os,sys
if not sys.flags.no_user_site:
    os.environ["PYTHONNOUSERSITE"]="1"
    os.execv(sys.executable,[sys.executable,"-s",*sys.argv])
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from herd.experiment import BASE,write_json,now


def load(path):
    return json.loads(Path(path).read_text())


def number(value,digits=4):
    return "---" if value is None else f"{value:.{digits}f}"


def scientific(value):
    if value==0:
        return r'\(0\)'
    mantissa,exponent=f"{value:.2e}".split("e")
    return rf"\({mantissa}\times10^{{{int(exponent)}}}\)"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite",type=Path,required=True)
    parser.add_argument("--wall-hours",type=float,default=2.)
    parser.add_argument("--destination",type=Path,default=BASE,
                        help="artifact root; permits isolated verification using completed smoke data")
    parser.add_argument("--require-replays",action="store_true")
    args=parser.parse_args()
    suite=args.suite.resolve()
    destination=args.destination.resolve()
    report=destination/"report"
    (report/"tables").mkdir(parents=True,exist_ok=True)
    summaries={method:load(suite/method/"summary.json") for method in ("herd","wo_c2f")}
    configs={method:load(suite/method/"config.json") for method in summaries}
    assert all(c["status"]=="complete" for c in configs.values())
    assert summaries['herd']['training_steps']==summaries['wo_c2f']['training_steps']
    assert summaries['herd']['initial_policy_sha256']==summaries['wo_c2f']['initial_policy_sha256']
    assert all(s['task']=='ObstacleTraverser-v0' and s['seed']==0 for s in summaries.values())
    rows={method:list(csv.DictReader((suite/method/"iterations.csv").open())) for method in summaries}
    plan=load(suite/"experiment_plan.json")
    block=plan['population']*plan['workers']*plan['rollout_steps']
    slowest_iteration=max(float(row['wall_seconds'])-(float(previous['wall_seconds']) if previous else 0.)
                          for records in rows.values() for previous,row in zip([None]+records[:-1],records))
    # Use the slowest observed iteration, not the most favorable method's rate.
    q=block/slowest_iteration
    fixed=load(suite/'hierarchy_diagnostics.json')['build_or_cache_load_seconds']
    allowance=args.wall_hours*3600
    safety=1.25
    if allowance<=fixed+safety*slowest_iteration:
        parser.error("wall allowance cannot accommodate one conservatively estimated iteration")
    iterations=max(1,int((allowance-fixed)/safety/slowest_iteration))
    iterations=min(iterations,25_000_000//block)
    budget={'created_at':now(),'status':'planned_not_executed',
            'wall_allowance_seconds':allowance,'allowance_per':'method and training seed',
            'safety_factor':safety,'fixed_seconds':fixed,
            'measured_slowest_iteration_seconds':slowest_iteration,
            'conservative_training_throughput':q,
            'common_training_budget':iterations*block,'iterations':iterations,
            'steps_per_iteration':block,'paper_reference_budget':25_000_000,
            'planned_training_seeds':[0,1,2,3],
            'budget_policy':'Researcher-selected 2-hour allowance per method/seed; not a user-imposed limit. Round complete matched outer iterations using slowest measured pilot iteration and 25% margin.',
            'assumptions':['same candidate horizon, workers, population, normalization and per-iteration evaluation as pilot',
                           'linear cost extrapolation is a plan, not a measured completion time',
                           'shared-workstation contention and changing morphologies can change cost',
                           'retains 128-step candidate segments; not a claim of matching Table 1 2048-step rollouts'],
            'methods':[]}
    for method,summary in summaries.items():
        budget['methods'].append({'method':method,'pilot_wall_seconds':summary['wall_seconds'],
                                  'pilot_training_steps':summary['training_steps'],
                                  'pilot_throughput':summary['training_steps']/summary['wall_seconds'],
                                  'estimated_main_seconds':fixed+safety*iterations*slowest_iteration,
                                  'reference_25m_seconds_without_safety':25_000_000/q})
    write_json(destination/'main_budget.json',budget)
    pilot_config=load(BASE/'configs/pilot_obstacle.json')
    pilot_config.update({key:plan[key] for key in pilot_config if key in plan})
    pilot_config['iterations']=iterations
    write_json(destination/'configs/main_timing_budget.json',pilot_config)
    table=[r'\begin{table*}[t]',r'\centering\small',
           r'\caption{Executed single-seed pilots. Returns are raw complete-episode validation scores. A missing mean return denotes an invalid mean design. Best-checkpoint scores are selected validation results, not independent test estimates.}',
           r'\label{tab:pilot}',r'\begin{tabular}{lrrrrrr}',r'\toprule',
           r'Method & Train steps & Eval steps & Wall (s) & Final mean & Best saved & GPU peak (MiB)\\',r'\midrule']
    for method,summary in summaries.items():
        label='HERD' if method=='herd' else 'HERD w/o C2F'
        table.append(f"{label} & {summary['training_steps']:,} & {summary['evaluation_steps']:,} & "
                     f"{summary['wall_seconds']:.1f} & {number(summary['final_mean_evaluation']['mean_return'])} & "
                     f"{number(summary['best_checkpoint_evaluation']['mean_return'])} & {summary['cuda_peak_allocated_bytes']/2**20:.1f} " + r'\\')
    table += [r'\bottomrule',r'\end{tabular}',r'\end{table*}']
    (report/'tables/results.tex').write_text('\n'.join(table)+'\n')
    table=[r'\begin{table}[t]',r'\centering\small',
           r'\caption{Frozen main-run plan derived from pilot timing; none of these planned runs has been executed.}',
           r'\label{tab:budget}',r'\begin{tabular}{lr}',r'\toprule',r'Item & Value\\',r'\midrule',
           f"Allowance per method/seed & {args.wall_hours:.1f} h " + r'\\',
           f"Slowest observed iteration & {slowest_iteration:.2f} s " + r'\\',
           f"Conservative throughput & {q:.2f} steps/s " + r'\\',
           f"Safety multiplier & {safety:.2f} " + r'\\',
           f"Common main iterations & {iterations:,} " + r'\\',
           f"Common main training steps & {iterations*block:,} " + r'\\',
           r'Planned independent seeds & 0, 1, 2, 3\\',
           r'Paper reference per seed & 25,000,000\\',
           r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (report/'tables/budget.tex').write_text('\n'.join(table)+'\n')
    herd=summaries['herd'];flat=summaries['wo_c2f']
    config=configs['herd']
    group_counts=sorted({int(row['group_count']) for row in rows['herd']})
    invalid=sum(row['cem_mean_valid']=='False' for row in rows['wo_c2f'])
    geom=load(suite/'hierarchy_diagnostics.json')
    boundary=1-max(x['max'] for x in geom['normalized_radius_by_group_count'].values())
    edge_error=max(abs(geom['edge_distance_min']-geom['target_edge_distance']),abs(geom['edge_distance_max']-geom['target_edge_distance']))
    macros={
      'PilotResultsSummary':f"Both requested pilots completed on CUDA device 1 with seed 0 and exactly {herd['training_steps']:,} physical training transitions per method. Their initial shared-controller parameter fingerprints match. HERD's final CEM-mean return was {number(herd['final_mean_evaluation']['mean_return'])}; the flat ablation's was {number(flat['final_mean_evaluation']['mean_return'])}. Best saved validation returns were {number(herd['best_checkpoint_evaluation']['mean_return'])} and {number(flat['best_checkpoint_evaluation']['mean_return'])}, respectively. These are short-pilot measurements, not the publication's full-budget scores. The flat mean was invalid in {invalid} of {len(rows['wo_c2f'])} iterations; those evaluations remain missing rather than being replaced by a repaired design.",
      'PilotBudgetSummary':f"We freeze one common main-run budget of {iterations*block:,} training transitions ({iterations} outer iterations) per method and independent seed. The planning allowance is {args.wall_hours:.1f} hours per method/seed, a researcher-selected resource policy rather than a user-imposed constraint. The calculation uses the slowest observed pilot iteration ({slowest_iteration:.2f} s), a 25\\% safety margin, and {fixed:.2f} s of hierarchy preparation. Main runs retain the tested 128-step candidate segments and per-iteration evaluation schedule; they are not mislabeled as Table 1's 2048-step rollout configuration. Four seeds are planned, and none of these main runs has been executed. The 25-million-step paper budget remains a separate reference.",
      'PilotConclusion':f"The artifact executes both morphology-search representations with a genuinely shared component controller, matched training steps, and verified persistence and task semantics. It does not establish the reported full-budget advantage of HERD. In this pilot, HERD decoded group counts were {', '.join(map(str,group_counts))}; therefore no coarse-to-fine transition was observed. The choice of a geometry scale that prevents fine nodes from dominating the origin, together with the short horizon and rapidly decaying search noise, limits what this pilot can say about long-run refinement. Independent seeds and additional controlled scale/horizon experiments are required before making performance claims.",
      'PilotHardwareSummary':f"The executed policy used {config['gpu_name']} on logical \\code{{cuda:1}}, with {config['workers']} persistent CPU simulator workers on a host reporting {config['cpu_count']} logical CPUs. The stack was Python {config['python']}, PyTorch {config['versions']['torch']}, EvoGym {config['versions']['evogym']}, Gymnasium {config['versions']['gymnasium']}, and NumPy {config['versions']['numpy']}. Timing was measured on a shared workstation; it is not an isolated hardware benchmark. Reported GPU peaks are this process's PyTorch allocated-memory peaks, not total device usage.",
      'PilotExecutionSummary':f"Both pilots were executed on 26 October 2026 (America/Phoenix). HERD began at \\code{{{config['started_at']}}} and the flat ablation at \\code{{{configs['wo_c2f']['started_at']}}}. The September--October labels in the supplied team plan remain planning labels and do not backdate this execution.",
      'HierarchyGeometrySummary':f"The selected hierarchy contains {geom['actual_size']:,} valid nodes with curvature 1 and scaling $\\tau={config['tau']:.1f}$. Zero tangent mean decodes to one design group, and the measured inward-edge fraction is {geom['radially_inward_edge_fraction']:.4f}. The minimum normalized boundary margin is {scientific(boundary)} and the maximum measured edge-length error is {scientific(edge_error)}. Reference-coordinate tests match the released Sarkar construction up to a global rotation. The source-like scale 1.2 fails the coarse-origin check on the full reconstructed hierarchy; using 5.0 is an explicit engineering choice, not recovery of a paper-specified value.",
      'ReproductionCommands':r'\begin{quote}\footnotesize\ttfamily SUITE=herd\_reproduction/outputs/pilot\_obstacle\_seed0\_20261026\par ./run.sh -m unittest discover -s herd\_reproduction/tests -v\par ./run.sh herd\_reproduction/run\_experiment.py --config herd\_reproduction/configs/pilot\_obstacle.json\par ./run.sh herd\_reproduction/finalize\_results.py --suite \$SUITE --require-replays\par ./run.sh herd\_reproduction/plot\_results.py --suite \$SUITE --budget-json herd\_reproduction/main\_budget.json\par cd herd\_reproduction/report\par latexmk -pdf -outdir=build main.tex\end{quote}'
    }
    h_mean=herd['final_mean_evaluation']['mean_return']
    f_mean=flat['final_mean_evaluation']['mean_return']
    if h_mean is not None and f_mean is not None:
        mean_order=np.sign(h_mean-f_mean)
        selected_order=np.sign(herd['best_observed_return']-flat['best_observed_return'])
        if mean_order!=selected_order:
            macros['PilotResultsSummary']+=' The ordering of the methods differs between final-mean and selected-checkpoint channels; a single unqualified performance ranking would therefore be misleading.'
    replay_notes=[]
    for method in summaries:
        path=suite/method/'replay.json'
        if not path.exists():
            if args.require_replays:
                parser.error(f"Canonical replay is missing: {path}")
            continue
        replay=load(path)
        comparison=replay['recorded_validation']
        status='meets' if comparison['matches'] else 'does not meet'
        label='HERD' if method=='herd' else 'HERD w/o C2F'
        replay_notes.append(f"{label}'s canonical replay on {replay['device']} {status} the preset tolerance "
                            f"{scientific(comparison['tolerance'])}; its absolute score difference is "
                            f"{scientific(comparison['absolute_error'])}. Its observation normalizer remained frozen.")
    cpu_path=suite/'herd/replay_cpu_check.json'
    cpu_plain=suite/'herd/replay_cpu_no_render.json'
    if cpu_path.exists():
        cpu=load(cpu_path)
        error=cpu['recorded_validation']['absolute_error']
        replay_notes.append(f"A separate HERD CPU check differs from its GPU validation by {scientific(error)}, "
                            "which exceeds the unchanged preset tolerance. This failed cross-device check is preserved; "
                            "the CPU score does not replace the GPU experimental measurement.")
        if cpu_plain.exists():
            difference=abs(load(cpu_plain)['mean_return']-cpu['mean_return'])
            replay_notes.append(f"CPU replay with and without rendering differs by {scientific(difference)} "
                                "for this checkpoint. These observations do not alone identify a unique numerical cause.")
    if replay_notes:
        macros['ReplayValidationSummary']=' '.join(replay_notes)
    (report/'generated_results.tex').write_text('% Generated from completed run artifacts by finalize_results.py.\n'+
      '\n'.join('\\newcommand{\\'+name+'}{'+text+'}' for name,text in macros.items())+'\n')
    write_json(destination/'results_index.json',{'generated_at':now(),'suite':str(suite.relative_to(BASE)),
      'task':'ObstacleTraverser-v0','runs':summaries,'budget_file':'main_budget.json',
      'herd_observed_group_counts':group_counts,'flat_invalid_mean_iterations':invalid})
    print(json.dumps({'common_budget':iterations*block,'iterations':iterations,'slowest_iteration_seconds':slowest_iteration,
                      'herd_groups':group_counts,'invalid_flat_means':invalid},indent=2))


if __name__=='__main__':
    main()
