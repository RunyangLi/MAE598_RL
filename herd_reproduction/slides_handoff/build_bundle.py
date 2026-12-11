"""Package measured presentation inputs without environments or model weights."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
from zoneinfo import ZoneInfo

import imageio.v2 as imageio

BASE=Path(__file__).resolve().parents[1]
HANDOFF=Path(__file__).resolve().parent
SUITE=BASE/'outputs/pilot_obstacle_seed0_20261026'


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination',type=Path,default=HANDOFF/'HERD_slides_materials')
    parser.add_argument('--archive',type=Path,default=BASE/'HERD_slides_materials.zip')
    args=parser.parse_args()
    destination=args.destination.resolve()
    archive=args.archive.resolve()
    if destination.exists() or archive.exists():
        parser.error('Destination/archive exists; choose new paths to preserve existing files.')
    destination.mkdir(parents=True)
    entries=[]

    def copy(source,target,role):
        source=Path(source)
        target_path=destination/target
        target_path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target_path)
        assert sha(source)==sha(target_path)
        entries.append({'path':target,'role':role,'source_relative_to_reproduction':str(source.relative_to(BASE)),
                        'bytes':target_path.stat().st_size,'sha256':sha(target_path)})

    copy(HANDOFF/'SLIDES_PROMPT.txt','SLIDES_PROMPT.txt','complete presentation-generation prompt')
    copy(HANDOFF/'00_START_HERE.md','00_START_HERE.md','download and local-use guide')
    copy(BASE/'report/report.pdf','report/reproduction_report.pdf','12-page measured reproduction report')
    copy(BASE/'report_latex_source.zip','reference/reproduction_report_latex.zip','standalone report LaTeX source')
    copy(BASE/'sources/HERD_ICLR2024.pdf','paper/HERD_ICLR2024_original.pdf','28-page original ICLR 2024 paper; not our results')
    copy(BASE/'sources/fig23_page25.png','paper/Fig23_original_page25.png','original Figure23 page; paper reference only')
    for source in sorted((BASE/'report/figures').iterdir()):
        if source.suffix in ('.png','.pdf','.json'):
            copy(source,'figures/'+source.name,'formal measured figure or figure-data provenance')
    for name in ('results_index.json','main_budget.json','validation.json','task_audit.json'):
        copy(BASE/name,'data/'+name,'completed-result index, task/validation evidence, or explicitly unexecuted plan')
    for name in ('experiment_plan.json','hierarchy_diagnostics.json','suite_summary.json'):
        copy(SUITE/name,'data/'+name,'matched pilot execution/geometry evidence')
    for method in ('herd','wo_c2f'):
        for name in ('config.json','summary.json','iterations.csv','evaluations.jsonl','replay.json','best_design.npz'):
            copy(SUITE/method/name,f'data/{method}/{name}','actual per-method configuration, measured results, or canonical GPU replay')
        for source in sorted((SUITE/method).glob('population_*.npz')):
            copy(source,f'data/{method}/{source.name}','actual sampled/mean morphology and CEM candidate data')
    for name in ('replay_cpu_check.json','replay_cpu_no_render.json'):
        copy(SUITE/'herd'/name,'data/herd/'+name,'documented CPU cross-device mismatch; not canonical video or GPU result')
    for name in ('geometry_diagnostics.json','main_geometry_seed_checks.json','paper_specification.json','repo_audit.md'):
        copy(BASE/'sources'/name,'audit/'+name,'source audit or explicitly scoped geometry evidence')
    copy(BASE/'report/references.bib','audit/references.bib','verified references')
    copy(BASE/'report/tables/traceability.tex','audit/traceability.tex','assignment requirements and evidence mapping')
    provenance=BASE/'report/sources/source_provenance.json'
    if provenance.is_file():
        copy(provenance,'audit/source_provenance.json','official template and bibliographic source verification')
    copy(BASE/'tests.log','audit/tests.log','23 completed unit/integration tests; not all possible validation checks')

    rows=[]
    posters=[]
    for method,stem in (('herd','herd_obstacle'),('wo_c2f','wo_c2f_obstacle')):
        summary=load(SUITE/method/'summary.json')
        replay=load(SUITE/method/'replay.json')
        assert summary['training_steps']==61440
        assert replay['device']=='cuda:1' and replay['recorded_validation']['matches']
        assert replay['normalizer_unchanged']
        assert not any(e['goal_reached'] for e in replay['episodes'])
        copy(BASE/'media'/f'{stem}.mp4',f'media/{stem}.mp4','canonical CUDA1 replay; neither method reached the goal')
        rows.append({'method':method,'training_seed':summary['seed'],
                     'training_steps':summary['training_steps'],'evaluation_steps':summary['evaluation_steps'],
                     'final_cem_mean_return':summary['final_mean_evaluation']['mean_return'],
                     'best_saved_validation_return':summary['best_checkpoint_evaluation']['mean_return'],
                     'best_selection_kind':summary['best_selection_kind'],'wall_seconds':summary['wall_seconds'],
                     'best_replay_displacement_m':replay['mean_displacement_m'],
                     'best_replay_steps':replay['steps'],'goal_rate':replay['goal_rate'],
                     'canonical_gpu_replay_error':replay['recorded_validation']['absolute_error'],
                     'best_design_groups':summary['best_design_stats']['group_count']})
        reader=imageio.get_reader(BASE/'media'/f'{stem}.mp4',format='FFMPEG')
        try:
            frame_count=reader.count_frames()
            assert frame_count==501
            for index in (0,250,500):
                step=index*2
                relative=f'media/posters/{stem}_step{step:04d}.png'
                path=destination/relative
                path.parent.mkdir(parents=True,exist_ok=True)
                imageio.imwrite(path,reader.get_data(index))
                entries.append({'path':relative,'role':'unaltered frame extracted from canonical MP4; not a new experiment',
                                'source_relative_to_reproduction':f'media/{stem}.mp4',
                                'frame_index':index,'simulation_step':step,
                                'bytes':path.stat().st_size,'sha256':sha(path)})
                posters.append({'path':relative,'source_video':f'media/{stem}.mp4',
                                'frame_index':index,'simulation_step':step})
        finally:
            reader.close()
    table=destination/'data/results_table.csv'
    with table.open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    entries.append({'path':'data/results_table.csv','role':'slide-ready table derived without rounding from measured summaries/replays',
                    'bytes':table.stat().st_size,'sha256':sha(table)})
    captures=destination/'media/posters/poster_capture.json'
    captures.write_text(json.dumps(posters,indent=2)+'\n',encoding='utf-8')
    entries.append({'path':'media/posters/poster_capture.json','role':'source video/frame mapping',
                    'bytes':captures.stat().st_size,'sha256':sha(captures)})
    manifest={'created_at':datetime.now(ZoneInfo('America/Phoenix')).isoformat(),
              'purpose':'Prepare slides from completed HERD ObstacleTraverser-v0 pilots; no new training required',
              'prompt_defaults':{'main_slides':18,'backup_slides':4,'language':'English slides / Chinese speaker notes',
                                 'duration_minutes':'15–18','aspect_ratio':'16:9'},
              'path_rule':'Use package-relative paths. Original absolute paths or outputs/... strings inside copied evidence are provenance only; resolve them through this manifest.',
              'excluded':['training environments','model weights','vendor repository','smoke figures','CPU-check videos'],
              'critical_results':rows,'files':entries}
    (destination/'INPUTS_MANIFEST.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    archive.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as zipped:
        for source in sorted(destination.rglob('*')):
            if source.is_file():
                zipped.write(source,str(Path(destination.name)/source.relative_to(destination)))
    with zipfile.ZipFile(archive) as zipped:
        assert zipped.testzip() is None
        members=zipped.namelist()
        assert all('.venv' not in name and not name.endswith('.pt') for name in members)
        assert not any('smoke_plots' in name or '_cpu_check.mp4' in name for name in members)
        assert len(members)==len(entries)+1
    for entry in entries:
        assert sha(destination/entry['path'])==entry['sha256']
    print(json.dumps({'archive':str(archive),'archive_bytes':archive.stat().st_size,
                      'archive_sha256':sha(archive),'input_files':len(entries),
                      'prompt':str(HANDOFF/'SLIDES_PROMPT.txt'),'staged_folder':str(destination)},indent=2))


if __name__=='__main__':
    main()
