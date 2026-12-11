"""Verify completed evidence and package a standalone ICRA LaTeX source ZIP."""
from __future__ import annotations
import os,sys
if not sys.flags.no_user_site:
    os.environ["PYTHONNOUSERSITE"]="1"
    os.execv(sys.executable,[sys.executable,"-s",*sys.argv])
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import zipfile
import imageio.v2 as imageio
from PIL import Image
from herd.experiment import BASE,write_json,now


def load(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',type=Path,required=True)
    args=parser.parse_args()
    suite=args.suite.resolve()
    report=BASE/'report'
    suite_summary=load(suite/'suite_summary.json')
    assert suite_summary['status']=='complete'
    runs={r['method']:r for r in suite_summary['runs']}
    assert set(runs)=={'herd','wo_c2f'}
    assert all(r['training_steps']==61440 for r in runs.values())
    assert runs['herd']['initial_policy_sha256']==runs['wo_c2f']['initial_policy_sha256']
    checks={}
    for method,summary in runs.items():
        run=suite/method
        config=load(run/'config.json')
        replay=load(run/'replay.json')
        assert config['status']=='complete' and config['device']=='cuda:1'
        assert replay['device']=='cuda:1'
        assert replay['normalizer_unchanged'] and not replay['normalizer_update']
        comparison=replay['recorded_validation']
        assert comparison['comparison_performed'] and comparison['matches'],(method,comparison)
        assert comparison['tolerance']==1e-5
        assert abs(comparison['recorded_score']-summary['best_observed_return'])<1e-12
        gif=Path(replay['export']['gif'])
        video=Path(replay['export']['video'])
        with Image.open(gif) as animation:
            frames=animation.n_frames
            assert animation.size==(800,400)
            assert animation.info.get('duration')==40 and animation.info.get('loop')==0
            animation.seek(frames-1);animation.convert('RGB').load()
        reader=imageio.get_reader(video,format='FFMPEG')
        try:
            metadata=reader.get_meta_data()
            video_frames=reader.count_frames()
            assert metadata['size']==(800,400) and metadata['fps']==25.
        finally:
            reader.close()
        assert frames==video_frames==replay['export']['frames']
        checks[method]={'training_steps':summary['training_steps'],
                        'evaluation_steps':summary['evaluation_steps'],
                        'canonical_replay_return':replay['mean_return'],
                        'canonical_replay_error':comparison['absolute_error'],
                        'canonical_replay_tolerance':comparison['tolerance'],
                        'normalizer_frozen':True,'frames':frames,
                        'gif':str(gif.relative_to(BASE)),'video':str(video.relative_to(BASE))}
    test_log=(BASE/'tests.log').read_text()
    assert 'Ran 23 tests' in test_log and '\nOK\n' in test_log
    assert load(BASE/'main_budget.json')['status']=='planned_not_executed'
    for name in ('pilot_returns','pilot_diagnostics','hierarchy','morphologies','budget'):
        assert (report/'figures'/f'{name}.pdf').is_file()
    plotting=load(report/'figures/plot_manifest.json')
    assert plotting['script_sha256']==sha256(BASE/'plot_results.py')
    for source in plotting['sources']:
        assert source['sha256']==sha256(source['path']),source['path']
    for name in ('ieeeconf.cls','IEEEtran.bst'):
        original=list((report/'template_original').rglob(name))
        assert original and any(sha256(report/name)==sha256(p) for p in original)
    pdf=report/'report.pdf'
    assert pdf.is_file()
    info=subprocess.check_output(['pdfinfo',str(pdf)],text=True)
    assert '612 x 792 pts' in info
    pages=int(re.search(r'Pages:\s+(\d+)',info).group(1))
    fonts=subprocess.check_output(['pdffonts',str(pdf)],text=True).splitlines()
    embedded_column=fonts[0].index('emb')
    assert all(line[embedded_column:embedded_column+3]=='yes' for line in fonts[2:] if line.strip())
    text=subprocess.check_output(['pdftotext',str(pdf),'-'],text=True)
    for forbidden in ('No completed pilot measurements are embedded','main-run budget table is not populated',
                      'completed numerical results table is intentionally absent'):
        assert forbidden not in text
    assert '61,440' in text and 'ObstacleTraverser' in text
    archive=BASE/'report_latex_source.zip'
    archive_files=[]
    for name in ('main.tex','ieeeconf.cls','IEEEtran.bst','references.bib','generated_results.tex','README_build.md'):
        archive_files.append((report/name,name))
    for directory in ('sections','tables','figures'):
        for path in sorted((report/directory).rglob('*')):
            if path.is_file() and path.suffix in ('.tex','.pdf','.png','.json'):
                archive_files.append((path,str(path.relative_to(report))))
    for name in ('source_provenance.json','paper_specification.json','repo_audit.md',
                 'geometry_diagnostics.json','main_geometry_seed_checks.json'):
        path=BASE/'sources'/name
        if path.is_file():
            archive_files.append((path,'audit/'+name))
    for path in (BASE/'main_budget.json',BASE/'task_audit.json',BASE/'results_index.json'):
        archive_files.append((path,'audit/'+path.name))
    for name in ('finalize_results.py','plot_results.py'):
        archive_files.append((BASE/name,'reproduction_scripts/'+name))
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as zipped:
        for path,name in archive_files:
            zipped.write(path,name)
    with zipfile.ZipFile(archive) as zipped:
        assert zipped.testzip() is None
        assert 'main.tex' in zipped.namelist() and 'ieeeconf.cls' in zipped.namelist()
    file_hashes={str(path.relative_to(BASE)):sha256(path) for path,_ in archive_files}
    for path in sorted((BASE/'herd').glob('*.py')):
        file_hashes[str(path.relative_to(BASE))]=sha256(path)
    for path in sorted((BASE/'tests').glob('test_*.py')):
        file_hashes[str(path.relative_to(BASE))]=sha256(path)
    checks['cpu_cross_device_check']=load(suite/'herd/replay_cpu_check.json')['recorded_validation']
    write_json(BASE/'validation.json',{'validated_at':now(),'status':'complete',
        'scope':'Executed one-seed matched-budget pilots and assignment Checkpoint 2; no main-run or full-paper performance claim.',
        'task':'ObstacleTraverser-v0','default_device':'cuda:1','unit_and_integration_tests':23,
        'checks':checks,'canonical_checks_passed':True,
        'cross_device_check_passed':False,'all_checks_passed':False,
        'documented_limitations':['CPU/GPU replay difference exceeds the preset tolerance; canonical same-device replay is separately verified',
                                 'No coarse-to-fine transition or full-paper performance result is established by this short single-seed pilot'],
        'paper_pdf_pages':pages,'all_pdf_fonts_embedded':True,
        'official_template_unmodified':True,'standalone_latex_zip':str(archive.relative_to(BASE)),
        'latex_zip_sha256':sha256(archive),'delivery_file_sha256':file_hashes,
        'hash_scope':'Delivery integrity snapshot, not a claim of identical hardware or wall time on rerun.'})
    print(json.dumps({'status':'complete','pages':pages,'source_zip':str(archive),
                      'source_zip_bytes':archive.stat().st_size,'runs':checks},indent=2))


if __name__=='__main__':
    main()
